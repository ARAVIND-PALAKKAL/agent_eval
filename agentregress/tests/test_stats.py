import numpy as np
import pytest

from agentregress.stats import (
    FAIL,
    INCONCLUSIVE,
    PASS,
    Runs,
    aa_check,
    compare_counts,
    decide,
    holm,
    per_scenario,
    wilson,
)


def test_wilson_known_values():
    lo, hi = wilson(0, 10)
    assert lo == pytest.approx(0.0) and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = wilson(10, 10)
    assert lo == pytest.approx(0.7225, abs=1e-3) and hi == pytest.approx(1.0)
    lo, hi = wilson(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-3)
    assert wilson(0, 0) == (0.0, 1.0)


def test_holm_known_example():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5]
    assert all(0 <= p <= 1 for p in holm([0.9, 0.8, 0.99]))


def test_decide_three_way_boundaries():
    assert decide(-0.03, 0.02, 0.05) == PASS
    assert decide(-0.12, -0.08, 0.05) == FAIL
    assert decide(-0.12, 0.01, 0.05) == INCONCLUSIVE
    assert decide(-0.05, 0.0, 0.05) == INCONCLUSIVE   # lower bound exactly at -margin: not PASS


def counts(p, n, s, rng):
    return rng.binomial(n, p, size=s), np.full(s, n)


def test_identical_agents_with_lots_of_data_pass():
    rng = np.random.default_rng(0)
    kb, nb = counts(0.9, 200, 16, rng)
    kc, nc = counts(0.9, 200, 16, rng)
    assert compare_counts(kb, nb, kc, nc, rng=rng).verdict == PASS


def test_large_drop_fails():
    rng = np.random.default_rng(0)
    kb, nb = counts(0.9, 40, 16, rng)
    kc, nc = counts(0.7, 40, 16, rng)
    v = compare_counts(kb, nb, kc, nc, rng=rng)
    assert v.verdict == FAIL and v.delta < -0.15 and v.ci_high < -0.05


def test_tiny_samples_are_inconclusive_not_pass():
    rng = np.random.default_rng(0)
    kb, nb = counts(0.9, 3, 16, rng)
    kc, nc = counts(0.9, 3, 16, rng)
    assert compare_counts(kb, nb, kc, nc, rng=rng).verdict == INCONCLUSIVE


def test_improvement_is_never_flagged():
    rng = np.random.default_rng(0)
    kb, nb = counts(0.6, 50, 16, rng)
    kc, nc = counts(0.95, 50, 16, rng)
    v = compare_counts(kb, nb, kc, nc, rng=rng)
    assert v.verdict == PASS and v.delta > 0.2


def test_perfect_scores_do_not_give_zero_width_interval():
    k = np.full(10, 20)
    n = np.full(10, 20)
    v = compare_counts(k, n, k, n, rng=np.random.default_rng(0))
    assert v.ci_high - v.ci_low > 0.01     # Jeffreys prior keeps uncertainty at the boundary


def test_resampling_scenarios_widens_the_interval():
    rng = np.random.default_rng(0)
    kb, nb = counts(0.9, 30, 12, rng)
    kc = np.minimum(nb, kb + rng.integers(-6, 3, size=12))
    a = compare_counts(kb, nb, kc, nb, rng=np.random.default_rng(1))
    b = compare_counts(kb, nb, kc, nb, rng=np.random.default_rng(1), resample_scenarios=True)
    assert (b.ci_high - b.ci_low) > (a.ci_high - a.ci_low)


def test_aa_check_false_fail_rate_is_low():
    rng = np.random.default_rng(3)
    passes = {f"s{i}": list(rng.binomial(1, 0.88, 30)) for i in range(16)}
    r = aa_check(Runs("v", passes), repeats=60, rng=rng)
    assert r["false_fail_rate"] <= 0.10
    assert r["noise_floor_p95"] > 0


def test_aa_needs_two_runs():
    with pytest.raises(ValueError):
        aa_check(Runs("v", {"a": [1], "b": [0]}))


def test_per_scenario_localises_the_regressed_scenario():
    base = Runs("b", {"a": [1] * 30, "b": [1] * 28 + [0] * 2, "c": [1] * 30})
    cand = Runs("c", {"a": [1] * 30, "b": [1] * 28 + [0] * 2, "c": [1] * 5 + [0] * 25})
    diffs = {d.scenario_id: d for d in per_scenario(base, cand)}
    assert diffs["c"].p_adj < 0.001 and diffs["c"].delta < -0.5
    assert diffs["a"].p_adj > 0.5 and diffs["b"].p_adj > 0.5
