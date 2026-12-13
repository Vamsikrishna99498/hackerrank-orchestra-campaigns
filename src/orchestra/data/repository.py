"""Read-only access to the dataset through named, cutoff-aware SQL views.

The agent never writes free SQL: it calls the named methods below. Every view reads the
one-row temp table `ctx`, which `set_case` fills, so the evidence cutoff is always applied.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from orchestra.schemas.request import MarketingRequest

_DATABASES = {
    "ads": "ads_db",
    "case_scopes": "case_scopes_db",
    "ad_limits": "ad_limits_db",
    "delivery_report": "delivery_report_db",
    "outcome_reports": "outcome_reports_db",
    "secondary_reports": "secondary_reports_db",
    "ab_tests": "ab_tests_db",
    "video_segment_metrics": "video_segment_metrics_db",
}
_VIEWS_SQL = Path(__file__).with_name("views.sql")

Row = dict[str, Any]


class Repository:
    def __init__(self, dataset_dir: str | Path):
        self.dataset_dir = Path(dataset_dir)
        self._con = sqlite3.connect(":memory:", uri=True)
        self._con.row_factory = sqlite3.Row
        for name, schema in _DATABASES.items():
            path = (self.dataset_dir / f"{name}.sqlite").resolve()
            self._con.execute(f"ATTACH DATABASE 'file:{path}?mode=ro' AS {schema}")
        self._con.executescript(_VIEWS_SQL.read_text(encoding="utf-8"))
        self._briefs = self._index_briefs()
        self.request: MarketingRequest | None = None

    # ------------------------------------------------------------------ setup
    def set_case(self, request: MarketingRequest) -> None:
        """Point every view at this case and its evidence cutoff."""
        self._con.execute("DELETE FROM ctx")
        self._con.execute(
            "INSERT INTO ctx VALUES (?, ?, ?, ?, ?)",
            (
                request.case_id,
                request.campaign_id,
                request.as_of.isoformat(),
                request.success_event,
                request.secondary_metric,
            ),
        )
        self.request = request

    def _rows(self, sql: str, params: tuple = ()) -> list[Row]:
        if self.request is None:
            raise RuntimeError("call set_case() before querying evidence")
        return [dict(r) for r in self._con.execute(sql, params)]

    # --------------------------------------------------------------- briefs
    def _index_briefs(self) -> dict[str, Path]:
        index: dict[str, Path] = {}
        for f in sorted((self.dataset_dir / "campaign_briefs").glob("*.md")):
            m = re.search(r"campaign_\d+", f.read_text(encoding="utf-8"))
            if m:
                index[m.group()] = f
        return index

    def brief(self, campaign_id: str) -> str:
        return self._briefs[campaign_id].read_text(encoding="utf-8")

    # ------------------------------------------------------------- evidence
    def scopes(self) -> list[Row]:
        """All scopes of the case, including ineligible ones and ones with no deliveries."""
        return self._rows(
            "SELECT s.* FROM case_scopes_db.case_scopes s, ctx WHERE s.case_id = ctx.case_id"
        )

    def slots(self) -> list[Row]:
        """(scope, ad) pairs that have run, with eligibility, caps and upcoming limits."""
        return self._rows("SELECT * FROM v_slots ORDER BY scope_id, ad_id")

    def delivery_metrics(self) -> list[Row]:
        """One row per delivery: spend, target outcome and target secondary, with statuses."""
        return self._rows("SELECT * FROM v_delivery_metrics ORDER BY scope_id, ad_id, delivery_id")

    def pooled_metrics(self) -> list[Row]:
        """One row per ad x scope, summing confirmed deliveries (see views.sql)."""
        return self._rows("SELECT * FROM v_pooled_metrics ORDER BY scope_id, ad_id")

    def deliveries(self) -> list[Row]:
        """Client deliveries with creative text and delivery dimensions."""
        return self._rows("SELECT * FROM v_case_delivery ORDER BY scope_id, ad_id, delivery_id")

    def outcome_snapshots(self, delivery_id: str | None = None) -> list[Row]:
        """Every visible outcome snapshot (all events) for client and peer deliveries."""
        sql = "SELECT * FROM v_outcome_visible"
        if delivery_id:
            return self._rows(
                sql + " WHERE delivery_id = ? ORDER BY event, reported_on", (delivery_id,)
            )
        return self._rows(sql + " ORDER BY delivery_id, event, reported_on")

    def secondary_snapshots(self, delivery_id: str | None = None) -> list[Row]:
        sql = "SELECT * FROM v_secondary_visible"
        if delivery_id:
            return self._rows(
                sql + " WHERE delivery_id = ? ORDER BY metric, reported_on", (delivery_id,)
            )
        return self._rows(sql + " ORDER BY delivery_id, metric, reported_on")

    def ab_arms(self) -> list[Row]:
        return self._rows("SELECT * FROM v_ab_arms ORDER BY comparison_id, arm_id, delivery_id")

    def video_segments(self, delivery_id: str | None = None) -> list[Row]:
        sql = "SELECT * FROM v_video_segments"
        if delivery_id:
            return self._rows(
                sql + " WHERE delivery_id = ? ORDER BY segment_start_ms", (delivery_id,)
            )
        return self._rows(sql + " ORDER BY delivery_id, segment_start_ms")

    def peer_deliveries(self) -> list[Row]:
        """Peer-brand deliveries for this campaign; use as benchmarks only when comparable."""
        return self._rows("SELECT * FROM v_peer_delivery ORDER BY delivery_id")

    # ------------------------------------------- creative metadata (no case needed)
    def all_ads(self) -> list[Row]:
        """Every ad in the catalog (client and peer). Not evidence: no cutoff applies."""
        return [dict(r) for r in self._con.execute("SELECT * FROM ads_db.ads ORDER BY ad_id")]

    def media_segment_boundaries(self) -> dict[str, list[tuple[int, int]]]:
        """Distinct (start_ms, end_ms) windows reported per video file, used to pick frames.
        Only timing is read here, never engagement, so no case cutoff is needed."""
        rows = self._con.execute(
            """SELECT DISTINCT a.media_path, v.segment_start_ms, v.segment_end_ms
               FROM video_segment_metrics_db.video_segment_metrics v
               JOIN delivery_report_db.delivery_report d ON d.delivery_id = v.delivery_id
               JOIN ads_db.ads a ON a.ad_id = d.ad_id
               ORDER BY a.media_path, v.segment_start_ms, v.segment_end_ms"""
        )
        out: dict[str, list[tuple[int, int]]] = {}
        for path, start, end in rows:
            out.setdefault(path, []).append((start, end))
        return out
