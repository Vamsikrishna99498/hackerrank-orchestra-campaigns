-- Evidence views. Rates and costs here are unrounded; metrics/ rounds them for output.
-- All of them read the one-row temp table `ctx`, so the evidence cutoff
-- (as_of) is applied everywhere and cannot be forgotten by a caller.
-- Attached schemas: ads_db, case_scopes_db, ad_limits_db, delivery_report_db,
-- outcome_reports_db, secondary_reports_db, ab_tests_db, video_segment_metrics_db.

CREATE TEMP TABLE ctx (
    case_id TEXT, campaign_id TEXT, as_of TEXT,
    success_event TEXT, secondary_metric TEXT
);

-- ---------------------------------------------------------------- deliveries
CREATE TEMP VIEW v_delivery AS
SELECT d.delivery_id, d.scope_id, s.case_id, d.ad_id, a.campaign_id, a.ad_source, a.brand,
       d.delivery_date, d.impressions, d.clicks, d.interactions, d.video_starts, d.spend_usd,
       a.ad_copy, a.cta, a.media_path,
       s.country, s.region, s.audience, s.platform, s.channel, s.device, s.os,
       s.language, s.age_band, s.eligible, s.max_spend_usd AS scope_cap_usd
FROM delivery_report_db.delivery_report d
JOIN case_scopes_db.case_scopes s ON s.scope_id = d.scope_id
JOIN ads_db.ads a ON a.ad_id = d.ad_id;

-- client deliveries of the current case that ran on or before the cutoff
CREATE TEMP VIEW v_case_delivery AS
SELECT v.* FROM v_delivery v, ctx
WHERE v.case_id = ctx.case_id AND v.ad_source = 'campaign' AND v.delivery_date <= ctx.as_of;

-- peer-brand deliveries linked to the current campaign (benchmarks only)
CREATE TEMP VIEW v_peer_delivery AS
SELECT v.* FROM v_delivery v, ctx
WHERE v.ad_source = 'peer' AND v.campaign_id = ctx.campaign_id AND v.delivery_date <= ctx.as_of;

CREATE TEMP VIEW v_scope_delivery_ids AS
SELECT delivery_id FROM v_case_delivery UNION SELECT delivery_id FROM v_peer_delivery;

-- ------------------------------------------------------------------ outcomes
-- Every visible snapshot, with a status and a rank. current_rank = 1 is the latest confirmed
-- snapshot (or the latest snapshot if none is confirmed). The measurement_definition text is
-- kept untouched: deciding whether it disqualifies the number is the LLM's job.
-- The judge node (N4) can pin the snapshot that is the signed final count, or mark a delivery's
-- outcome unusable. Its choices live in outcome_choice and are cleared by set_case().
CREATE TEMP TABLE outcome_choice (
    delivery_id TEXT, event TEXT, report_id TEXT, usable INTEGER DEFAULT 1,
    PRIMARY KEY (delivery_id, event)
);

CREATE TEMP VIEW v_outcome_visible AS
WITH vis AS (
    SELECT o.report_id, o.delivery_id, o.event, o.stage, o.count, o.reported_on,
           o.settles_on, o.measurement_definition,
           (c.report_id IS NOT NULL AND c.report_id = o.report_id) AS pinned,
           CASE WHEN c.usable = 0 THEN 'excluded'
                WHEN o.count IS NULL AND o.settles_on > ctx.as_of THEN 'pending'
                WHEN o.count IS NULL THEN 'unavailable'
                WHEN o.settles_on IS NOT NULL AND o.settles_on > ctx.as_of THEN 'pending'
                ELSE 'confirmed' END AS status
    FROM outcome_reports_db.outcome_reports o
    CROSS JOIN ctx
    LEFT JOIN outcome_choice c ON c.delivery_id = o.delivery_id AND c.event = o.event
    WHERE o.reported_on <= ctx.as_of
      AND o.delivery_id IN (SELECT delivery_id FROM v_scope_delivery_ids)
)
SELECT vis.*,
       ROW_NUMBER() OVER (PARTITION BY delivery_id, event
           ORDER BY CASE WHEN pinned THEN 0 ELSE 1 END,
                    CASE WHEN status = 'confirmed' THEN 0 ELSE 1 END,
                    reported_on DESC, report_id DESC) AS current_rank,
       COUNT(*) OVER (PARTITION BY delivery_id, event) AS n_snapshots
FROM vis;

-- ----------------------------------------------------------------- secondary
CREATE TEMP VIEW v_secondary_visible AS
WITH vis AS (
    SELECT r.report_id, r.delivery_id, r.metric, r.numerator, r.denominator, r.window_days,
           r.reported_on, r.settles_on,
           CASE WHEN r.numerator IS NULL AND r.settles_on > ctx.as_of THEN 'pending'
                WHEN r.numerator IS NULL OR r.denominator IS NULL OR r.denominator = 0
                     THEN 'unavailable'
                WHEN r.settles_on IS NOT NULL AND r.settles_on > ctx.as_of THEN 'pending'
                ELSE 'confirmed' END AS status,
           CASE WHEN r.numerator IS NOT NULL AND r.denominator > 0
                THEN 100.0 * r.numerator / r.denominator END AS rate_pct,
           (r.metric = ctx.secondary_metric) AS is_target_metric
    FROM secondary_reports_db.secondary_reports r, ctx
    WHERE r.reported_on <= ctx.as_of
      AND r.delivery_id IN (SELECT delivery_id FROM v_scope_delivery_ids)
)
SELECT vis.*,
       ROW_NUMBER() OVER (PARTITION BY delivery_id, metric
           ORDER BY CASE WHEN status = 'confirmed' THEN 0 ELSE 1 END,
                    reported_on DESC, report_id DESC) AS current_rank,
       COUNT(*) OVER (PARTITION BY delivery_id, metric) AS n_snapshots
FROM vis;

-- ------------------------------------------------- per-delivery metrics (rows)
CREATE TEMP VIEW v_delivery_metrics AS
SELECT d.delivery_id, d.scope_id, d.ad_id, d.delivery_date,
       d.impressions, d.clicks, d.interactions, d.video_starts, d.spend_usd,
       o.report_id AS outcome_report_id, o.count AS outcome_count,
       COALESCE(o.status, 'unavailable') AS outcome_status,
       o.reported_on AS outcome_reported_on, o.settles_on AS outcome_settles_on,
       o.measurement_definition AS outcome_definition,
       COALESCE(o.n_snapshots, 0) AS outcome_snapshots,
       CASE WHEN o.status = 'confirmed' AND o.count > 0
            THEN d.spend_usd / o.count END AS cost_per_outcome,
       s.report_id AS secondary_report_id, s.numerator AS secondary_numerator,
       s.denominator AS secondary_denominator, s.window_days AS secondary_window_days,
       COALESCE(s.status, 'unavailable') AS secondary_status,
       s.reported_on AS secondary_reported_on, s.settles_on AS secondary_settles_on,
       s.rate_pct AS secondary_rate_pct
FROM v_case_delivery d
LEFT JOIN v_outcome_visible o
       ON o.delivery_id = d.delivery_id AND o.current_rank = 1
      AND o.event = (SELECT success_event FROM ctx)
LEFT JOIN v_secondary_visible s
       ON s.delivery_id = d.delivery_id AND s.current_rank = 1
      AND s.metric = (SELECT secondary_metric FROM ctx);

-- -------------------------------------- pooled metrics (one row per ad x scope)
-- Pooling only sums deliveries whose value is confirmed; the status columns say how many
-- deliveries were left out and why. Whether pooling is fair is a judgment for the planner.
CREATE TEMP VIEW v_pooled_metrics AS
WITH agg AS (
    SELECT scope_id, ad_id,
           COUNT(*) AS n_deliveries,
           GROUP_CONCAT(delivery_id) AS delivery_ids,
           SUM(spend_usd) AS spend_usd,
           SUM(CASE WHEN outcome_status = 'confirmed' THEN spend_usd END) AS spend_confirmed_usd,
           SUM(CASE WHEN outcome_status = 'confirmed' THEN outcome_count END) AS outcomes,
           SUM(outcome_status = 'confirmed') AS n_outcome_confirmed,
           SUM(outcome_status = 'pending') AS n_outcome_pending,
           SUM(CASE WHEN secondary_status = 'confirmed' THEN secondary_numerator END)
               AS secondary_numerator,
           SUM(CASE WHEN secondary_status = 'confirmed' THEN secondary_denominator END)
               AS secondary_denominator,
           SUM(secondary_status = 'confirmed') AS n_secondary_confirmed,
           SUM(secondary_status = 'pending') AS n_secondary_pending
    FROM v_delivery_metrics GROUP BY scope_id, ad_id
)
SELECT agg.*,
       CASE WHEN n_outcome_confirmed = n_deliveries THEN 'confirmed'
            WHEN n_outcome_confirmed > 0 THEN 'partial'
            WHEN n_outcome_pending > 0 THEN 'pending' ELSE 'unavailable' END AS outcome_status,
       CASE WHEN outcomes > 0 THEN spend_confirmed_usd / outcomes END
            AS cost_per_outcome,
       CASE WHEN n_secondary_confirmed = n_deliveries THEN 'confirmed'
            WHEN n_secondary_confirmed > 0 THEN 'partial'
            WHEN n_secondary_pending > 0 THEN 'pending' ELSE 'unavailable' END AS secondary_status,
       CASE WHEN secondary_denominator > 0
            THEN 100.0 * secondary_numerator / secondary_denominator END
            AS secondary_rate_pct
FROM agg;

-- ------------------------------------------------------------ spend limits
-- Limits are versioned. The binding one is the latest row already in effect at as_of;
-- rows announced (reported_on <= as_of) but not yet in effect are "upcoming".
CREATE TEMP VIEW v_ad_limit_current AS
SELECT * FROM (
    SELECT l.*, ROW_NUMBER() OVER (PARTITION BY l.scope_id, l.ad_id
               ORDER BY l.effective_on DESC, l.reported_on DESC, l.limit_id DESC) AS rn
    FROM ad_limits_db.ad_limits l, ctx
    WHERE l.effective_on <= ctx.as_of AND l.reported_on <= ctx.as_of
) WHERE rn = 1;

CREATE TEMP VIEW v_ad_limit_upcoming AS
SELECT * FROM (
    SELECT l.*, ROW_NUMBER() OVER (PARTITION BY l.scope_id, l.ad_id
               ORDER BY l.effective_on ASC, l.limit_id ASC) AS rn
    FROM ad_limits_db.ad_limits l, ctx
    WHERE l.effective_on > ctx.as_of AND l.reported_on <= ctx.as_of
) WHERE rn = 1;

-- --------------------------------------------------------------------- slots
-- Every (scope, ad) pair that has run in the case, with eligibility and the spend caps.
CREATE TEMP VIEW v_slots AS
SELECT p.scope_id, p.ad_id,
       s.eligible, s.max_spend_usd AS scope_cap_usd,
       c.limit_id AS ad_limit_id, c.max_spend_usd AS ad_limit_usd,
       c.remaining_capacity AS ad_remaining_capacity,
       c.effective_on AS ad_limit_effective_on, c.reason AS ad_limit_reason,
       u.limit_id AS upcoming_limit_id, u.max_spend_usd AS upcoming_limit_usd,
       u.effective_on AS upcoming_limit_effective_on, u.reason AS upcoming_limit_reason,
       CASE WHEN s.eligible = 0 THEN 0
            WHEN s.max_spend_usd IS NULL AND c.max_spend_usd IS NULL THEN NULL
            ELSE MIN(COALESCE(s.max_spend_usd, 1e12), COALESCE(c.max_spend_usd, 1e12))
       END AS effective_cap_usd
FROM (SELECT DISTINCT scope_id, ad_id FROM v_case_delivery) p
JOIN case_scopes_db.case_scopes s ON s.scope_id = p.scope_id
LEFT JOIN v_ad_limit_current c ON c.scope_id = p.scope_id AND c.ad_id = p.ad_id
LEFT JOIN v_ad_limit_upcoming u ON u.scope_id = p.scope_id AND u.ad_id = p.ad_id;

-- ------------------------------------------------------------ A/B comparisons
CREATE TEMP VIEW v_ab_arms AS
SELECT t.comparison_id, t.arm_id, t.delivery_id, t.assignment_method, t.changed_element,
       t.held_fixed, t.reported_on, d.scope_id, d.ad_id, d.spend_usd,
       m.outcome_count, m.outcome_status, m.cost_per_outcome,
       m.secondary_numerator, m.secondary_denominator, m.secondary_status,
       m.secondary_rate_pct
FROM ab_tests_db.ab_tests t, ctx
JOIN v_delivery d ON d.delivery_id = t.delivery_id
LEFT JOIN v_delivery_metrics m ON m.delivery_id = t.delivery_id
WHERE t.reported_on <= ctx.as_of
  AND t.comparison_id IN (
        SELECT comparison_id FROM ab_tests_db.ab_tests
        WHERE delivery_id IN (SELECT delivery_id FROM v_scope_delivery_ids));

-- ------------------------------------------------------------ video segments
CREATE TEMP VIEW v_video_segments AS
SELECT v.segment_report_id, v.delivery_id, d.ad_id, d.scope_id,
       v.segment_start_ms, v.segment_end_ms,
       printf('%02d:%02d', v.segment_start_ms / 60000, (v.segment_start_ms / 1000) % 60)
           || '–' ||
       printf('%02d:%02d', v.segment_end_ms / 60000, (v.segment_end_ms / 1000) % 60)
           AS window_label,
       v.playbacks_at_start, v.playbacks_at_end, v.cta_clicks,
       ROUND(100.0 * v.playbacks_at_end / NULLIF(v.playbacks_at_start, 0), 1) AS retention_pct,
       ROUND(100.0 * v.cta_clicks / NULLIF(v.playbacks_at_start, 0), 2) AS cta_per_100_playbacks,
       v.reported_on
FROM video_segment_metrics_db.video_segment_metrics v, ctx
JOIN v_delivery d ON d.delivery_id = v.delivery_id
WHERE v.reported_on <= ctx.as_of
  AND v.delivery_id IN (SELECT delivery_id FROM v_scope_delivery_ids);
