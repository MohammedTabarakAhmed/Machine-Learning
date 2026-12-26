import pytest

from demo_core import InputError, RateLimitError, clean_text, parse_number, record_request


def test_input_validation_removes_control_characters_and_rejects_empty_or_long_values():
    assert clean_text("  4\x00.5\n") == "4.5"
    with pytest.raises(InputError, match="Enter a value"):
        clean_text(" \t\x00")
    with pytest.raises(InputError, match="500 characters"):
        clean_text("x" * 501)
    with pytest.raises(InputError, match="finite"):
        parse_number(float("inf"), "value")


def test_session_limit_is_ten_requests_per_rolling_hour(monkeypatch):
    monkeypatch.setenv("MAX_DAILY_REQUESTS", "200")
    import demo_core

    monkeypatch.setattr(demo_core, "_global_day", "")
    monkeypatch.setattr(demo_core, "_global_count", 0)
    state = {}
    for _ in range(10):
        record_request(state, now=1_800_000_000)
    with pytest.raises(RateLimitError, match="10 model requests per hour"):
        record_request(state, now=1_800_000_001)
    record_request(state, now=1_800_003_601)


def test_process_daily_limit_is_visible(monkeypatch):
    monkeypatch.setenv("MAX_DAILY_REQUESTS", "1")
    import demo_core

    monkeypatch.setattr(demo_core, "_global_day", "")
    monkeypatch.setattr(demo_core, "_global_count", 0)
    record_request({}, now=1_800_000_000)
    with pytest.raises(RateLimitError, match="daily request limit"):
        record_request({}, now=1_800_000_001)
