import threading
from decimal import Decimal
from types import SimpleNamespace as NS

import pytest

from spendcap import Budget, BudgetExceeded, guarded, record_anthropic, record_openai

PRICES = {"m": {"input": 8, "output": 40}, "c": {"input": 10, "output": 20, "cached_input": 1}}


def test_cost_exact():
    b = Budget(100, PRICES)
    assert b.record("m", 1_000_000, 1_000_000) == 48.0
    assert b.summary()["spent"] == 48.0


def test_thresholds_fire_once_each():
    seen = []
    b = Budget(10, PRICES, on_warn=lambda f, s, l: seen.append((f, s, l)))
    b.record("m", 0, 130_000)   # 5.2 -> 0.5 fires
    b.record("m", 0, 10_000)    # 5.6 -> nothing new
    assert [t[0] for t in seen] == [0.5]
    b.record("m", 0, 50_000)    # 7.6 -> still below 0.8
    b.record("m", 0, 20_000)    # 8.4 -> 0.8
    b.record("m", 0, 10_000)    # 8.8 -> nothing
    assert [t[0] for t in seen] == [0.5, 0.8]
    assert seen[1][2] == 10.0 and seen[1][1] == pytest.approx(8.4)


def test_one_call_crossing_two_thresholds_fires_both():
    seen = []
    b = Budget(10, PRICES, on_warn=lambda f, s, l: seen.append(f))
    b.record("m", 0, 225_000)  # 9.0
    assert seen == [0.5, 0.8]


def test_exceed_raises_after_record():
    b = Budget(1, PRICES)
    with pytest.raises(BudgetExceeded) as e:
        b.record("m", 0, 50_000)  # 2.0
    assert e.value.spent == 2.0 and e.value.limit == 1.0 and e.value.model == "m"
    assert b.summary()["calls"] == 1  # it was recorded


def test_exactly_at_limit_does_not_raise():
    b = Budget(2, PRICES)
    b.record("m", 0, 50_000)
    assert b.remaining == 0.0


def test_check_can_spend_before():
    b = Budget(1, PRICES)
    b.check_can_spend(0.9)
    b.record("m", 0, 20_000)  # 0.8
    with pytest.raises(BudgetExceeded) as e:
        b.check_can_spend(0.3, model="m")
    assert e.value.spent == 0.8 and b.summary()["calls"] == 1


def test_unknown_model_fails_closed():
    b = Budget(1, PRICES)
    with pytest.raises(ValueError):
        b.record("nope", 10, 10)
    assert b.summary()["calls"] == 0 and b.spent == 0


def test_cached_uses_cached_price():
    b = Budget(100, PRICES)
    c = b.record("c", 1_000_000, 0, cached_input_tokens=400_000)
    assert c == pytest.approx(0.6 * 10 + 0.4 * 1)


def test_cached_falls_back_to_input_price():
    b = Budget(100, PRICES)
    assert b.record("m", 1_000_000, 0, cached_input_tokens=400_000) == 8.0


def test_openai_object_and_dict():
    b = Budget(100, PRICES)
    r = NS(model="c", usage=NS(input_tokens=1_000_000, output_tokens=0,
                               input_tokens_details=NS(cached_tokens=500_000)))
    assert record_openai(b, r) == pytest.approx(5.5)
    d = {"model": "m", "usage": {"input_tokens": 1_000_000, "output_tokens": 100_000}}
    assert record_openai(b, d) == pytest.approx(12.0)


def test_openai_legacy_names():
    b = Budget(100, PRICES)
    d = {"model": "m", "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0,
                                 "prompt_tokens_details": {"cached_tokens": 0}}}
    assert record_openai(b, d) == 8.0


def test_anthropic_form_with_cache_read():
    b = Budget(100, PRICES)
    r = NS(model="c", usage=NS(input_tokens=600_000, output_tokens=0, cache_read_input_tokens=400_000))
    assert record_anthropic(b, r) == pytest.approx(6.4)
    assert record_anthropic(b, {"model": "m", "usage": {"input_tokens": 1, "output_tokens": 0}}) == pytest.approx(8e-6)


def test_helper_missing_usage_raises():
    with pytest.raises(ValueError):
        record_openai(Budget(1, PRICES), {"model": "m"})


def test_thread_safety_20_threads():
    b = Budget(1000, PRICES)

    def work():
        for _ in range(100):
            b.record("m", 1000, 1000)  # 0.048

    ts = [threading.Thread(target=work) for _ in range(20)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    s = b.summary()
    assert s["calls"] == 2000
    assert s["spent"] == 96.0
    assert s["models"]["m"]["input_tokens"] == 2_000_000


def test_warning_fires_once_under_threads():
    seen = []
    b = Budget(50, PRICES, on_warn=lambda f, s, l: seen.append(f))
    ts = [threading.Thread(target=lambda: [b.record("m", 0, 1000) for _ in range(50)]) for _ in range(20)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(seen) == [0.5, 0.8]


def test_summary_math_exact():
    b = Budget(1, PRICES)
    for _ in range(3):
        b.record("m", 1, 1)  # 0.000048 each
    s = b.summary()
    assert s["spent"] == 0.000144
    assert s["remaining"] == 0.999856
    assert s["limit"] == 1.0 and s["calls"] == 3
    assert s["models"]["m"]["cost"] == 0.000144


def test_guarded_runs_cleanup_and_reraises():
    b = Budget(1, PRICES)
    got = []
    with pytest.raises(BudgetExceeded):
        with guarded(b, cleanup=got.append):
            b.record("m", 0, 50_000)
    assert len(got) == 1 and isinstance(got[0], BudgetExceeded)


def test_guarded_decorator_and_no_cleanup_on_other_errors():
    b = Budget(1, PRICES)
    got = []

    @guarded(b, cleanup=got.append)
    def boom():
        raise KeyError("x")

    with pytest.raises(KeyError):
        boom()
    assert got == []


def test_bad_config():
    with pytest.raises(ValueError):
        Budget(0, PRICES)
    with pytest.raises(ValueError):
        Budget(1, {"x": {"input": 1}})
