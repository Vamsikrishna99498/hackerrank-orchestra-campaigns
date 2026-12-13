import pytest
from pydantic import BaseModel

from orchestra.config import Settings, load_settings
from orchestra.llm.cache import DiskCache
from orchestra.llm.client import LLMClient
from orchestra.llm.factory import LangChainBackend, is_fatal_provider_error
from orchestra.llm.fake import FakeBackend
from orchestra.llm.types import LLMUnavailable, MissingApiKey, NonRetryableError
from orchestra.llm.usage import UsageLog, summarize


class Answer(BaseModel):
    ad: str
    usd: int


MSG = [{"role": "user", "content": "which ad?"}]


def client(backend, tmp_path, **kw):
    kw.setdefault("sleep", lambda s: None)
    return LLMClient(
        backend, cache=DiskCache(tmp_path / "cache"), usage=UsageLog(tmp_path / "u.jsonl"), **kw
    )


def test_structured_call_returns_a_validated_model(tmp_path):
    c = client(FakeBackend([Answer(ad="ad_12", usd=55)]), tmp_path)
    assert c.structured(MSG, Answer, label="plan", case_id="case_01") == Answer(ad="ad_12", usd=55)


def test_second_identical_call_is_served_from_cache_and_still_counted(tmp_path):
    backend = FakeBackend([Answer(ad="ad_12", usd=55)])
    c = client(backend, tmp_path)
    c.structured(MSG, Answer, label="plan", case_id="case_01")
    c.structured(MSG, Answer, label="plan", case_id="case_01")
    assert len(backend.calls) == 1  # no second paid call
    recs = UsageLog(tmp_path / "u.jsonl").records()
    assert [r.cached for r in recs] == [False, True]
    assert recs[0].input_tokens == recs[1].input_tokens > 0  # replay keeps original tokens
    s = summarize(recs)
    assert s["total"]["calls"] == 2 and s["total"]["cached_calls"] == 1 and s["cases"] == 1


def test_cache_key_depends_on_prompt_schema_and_model(tmp_path):
    k = DiskCache.key
    base = k("m", MSG, Answer, 0.0)
    assert base != k("m", [{"role": "user", "content": "other"}], Answer, 0.0)
    assert base != k("m2", MSG, Answer, 0.0)
    assert base != k("m", MSG, None, 0.0)
    assert base == k("m", MSG, Answer, 0.0)


def test_retries_then_succeeds_with_backoff(tmp_path):
    sleeps: list[float] = []
    backend = FakeBackend([RuntimeError("429"), "not json", Answer(ad="ad_13", usd=110)])
    c = client(backend, tmp_path, sleep=sleeps.append, requests_per_minute=0)
    assert c.structured(MSG, Answer, label="plan").ad == "ad_13"
    assert len(backend.calls) == 3 and sleeps == [2, 4]  # exponential backoff


def test_gives_up_with_llm_unavailable_and_caches_nothing(tmp_path):
    backend = FakeBackend([RuntimeError("quota exhausted")])
    c = client(backend, tmp_path, max_retries=2)
    with pytest.raises(LLMUnavailable):
        c.text(MSG, label="plan")
    assert len(backend.calls) == 3
    assert UsageLog(tmp_path / "u.jsonl").records() == []
    assert not list((tmp_path / "cache").rglob("*.json"))


def test_rate_limiter_spaces_calls(tmp_path):
    now = [0.0]
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        now[0] += s

    backend = FakeBackend(lambda m, s: f"reply {len(m[0]['content'])}")
    c = LLMClient(backend, requests_per_minute=10, sleep=sleep, clock=lambda: now[0])
    c.text([{"role": "user", "content": "a"}], label="x")
    c.text([{"role": "user", "content": "bb"}], label="x")
    assert sleeps == [pytest.approx(6.0)]  # 60s / 10 rpm between paid calls


def test_summary_groups_by_model(tmp_path):
    log = UsageLog(tmp_path / "u.jsonl")
    for model, cached in [("a", False), ("a", True), ("b", False)]:
        c = LLMClient(
            FakeBackend(["hello world"], model_name=model), usage=log, requests_per_minute=0
        )
        c.text([{"role": "user", "content": model + str(cached)}], label="x", case_id="c")
    s = summarize(log.records())
    assert set(s["per_model"]) == {"a", "b"} and s["per_model"]["a"]["calls"] == 2
    assert s["total"]["total_tokens"] == s["total"]["input_tokens"] + s["total"]["output_tokens"]


def test_settings_read_env_and_never_hold_the_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("LLM_API_KEY_ENV", "MY_TEST_KEY")
    monkeypatch.setenv("MY_TEST_KEY", "sekret-value")
    s = Settings()
    assert (s.llm_provider, s.llm_model, s.llm_api_key_env) == ("groq", "some-model", "MY_TEST_KEY")
    assert "sekret-value" not in repr(s) and "sekret-value" not in s.model_dump_json()
    assert s.api_key() == "sekret-value"


def test_missing_key_fails_clearly_before_any_network_call(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY_ENV", "KEY_THAT_IS_NOT_SET")
    monkeypatch.delenv("KEY_THAT_IS_NOT_SET", raising=False)
    with pytest.raises(MissingApiKey, match="KEY_THAT_IS_NOT_SET"):
        LangChainBackend(Settings())


def test_load_settings_reads_dotenv_but_real_env_wins(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("LLM_MODEL=from-dotenv\nLLM_PROVIDER=from-dotenv\nMY_DOTENV_KEY=abc\n")
    for name in ("LLM_MODEL", "MY_DOTENV_KEY"):
        monkeypatch.setenv(name, "placeholder")  # registers the variable for restore on teardown
        monkeypatch.delenv(name)
    monkeypatch.setenv("LLM_PROVIDER", "from-real-env")
    s = load_settings(env)
    assert s.llm_model == "from-dotenv"  # taken from the file
    assert s.llm_provider == "from-real-env"  # real environment variable has priority
    import os

    assert os.environ["MY_DOTENV_KEY"] == "abc"  # visible to api_key() and LangChain


def test_non_retryable_error_fails_fast_without_backoff(tmp_path):
    sleeps: list[float] = []
    backend = FakeBackend([NonRetryableError("404 NOT_FOUND: model gone")])
    c = client(backend, tmp_path, sleep=sleeps.append, requests_per_minute=0)
    with pytest.raises(LLMUnavailable, match="not retrying"):
        c.text(MSG, label="x")
    assert len(backend.calls) == 1 and sleeps == []


def test_provider_error_classification():
    assert is_fatal_provider_error(RuntimeError("404 NOT_FOUND. no longer available to new users"))
    assert is_fatal_provider_error(RuntimeError("400 INVALID_ARGUMENT: API key not valid"))
    assert not is_fatal_provider_error(RuntimeError("429 RESOURCE_EXHAUSTED: quota"))
    assert not is_fatal_provider_error(RuntimeError("503 UNAVAILABLE: overloaded"))
