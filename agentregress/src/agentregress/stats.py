"""Statistics for deciding whether a candidate agent is worse than a baseline.

The framing is a **non-inferiority test on the pass rate**, not a significance test for
"any difference". A gate that fails on every statistically detectable but practically
irrelevant wobble is useless in CI, and one that never fails on a real drop is worse; so
the user states a *margin* (the largest drop they accept) and the verdict has three
outcomes:

* ``PASS``          confident the drop is smaller than the margin
* ``FAIL``          confident the drop is larger than the margin
* ``INCONCLUSIVE``  the data cannot tell -> run more samples

``INCONCLUSIVE`` is the honest answer when n is small, and exposing it (instead of
rounding it to pass or fail) is the main design decision of this module.

Inference is over the *fixed scenario suite*: the question is "is this agent worse on
these tasks", with uncertainty coming from run-to-run randomness. Pass rates are given
Jeffreys-prior Beta posteriors so that a scenario passing 10/10 is not treated as having
zero variance.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import fisher_exact

PASS, FAIL, INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"


# --------------------------------------------------------------------------- intervals
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, float(centre - half)), min(1.0, float(centre + half)))


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adj[i] = min(1.0, running)
    return adj


# --------------------------------------------------------------------------- data
@dataclass
class Runs:
    """Per-scenario pass/fail outcomes for one agent version."""

    version: str
    passes: dict[str, list[int]]  # scenario_id -> 0/1 per sample
    failed_checks: Counter = field(default_factory=Counter)  # check name -> failing runs
    n_runs: int = 0


def load_runs(path: str | Path) -> Runs:
    passes: dict[str, list[int]] = {}
    fails: Counter = Counter()
    versions: set[str] = set()
    n = 0
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            passes.setdefault(r["scenario_id"], []).append(1 if r["passed"] else 0)
            fails.update(r.get("failed_checks", []))
            versions.add(r["version"])
            n += 1
    if not passes:
        raise ValueError(f"{path}: no runs found")
    if len(versions) > 1:
        raise ValueError(f"{path}: mixes versions {sorted(versions)}; one version per file")
    return Runs(versions.pop(), passes, fails, n)


# --------------------------------------------------------------------------- core test
@dataclass
class Verdict:
    verdict: str
    delta: float  # candidate - baseline mean pass rate (negative = worse)
    ci_low: float
    ci_high: float
    margin: float
    alpha: float
    n_scenarios: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decide(ci_low: float, ci_high: float, margin: float) -> str:
    """Non-inferiority decision from a one-sided-per-tail interval for delta."""
    if ci_low > -margin:
        return PASS
    if ci_high < -margin:
        return FAIL
    return INCONCLUSIVE


def compare_counts(
    kb: np.ndarray,
    nb: np.ndarray,
    kc: np.ndarray,
    nc: np.ndarray,
    margin: float = 0.05,
    alpha: float = 0.05,
    n_draws: int = 4000,
    rng: np.random.Generator | None = None,
    resample_scenarios: bool = False,
) -> Verdict:
    """Compare per-scenario success counts (baseline b, candidate c).

    ``delta`` is the mean over scenarios of (candidate rate - baseline rate). Its interval
    comes from Beta(k+1/2, n-k+1/2) posterior draws of each scenario's true pass rate.
    ``resample_scenarios=True`` additionally resamples the scenarios themselves, widening
    the interval to cover "a new suite of similar tasks" rather than this exact suite.
    """
    rng = rng or np.random.default_rng(0)
    kb, nb, kc, nc = (np.asarray(a, dtype=float) for a in (kb, nb, kc, nc))
    s = len(kb)
    pb = rng.beta(kb + 0.5, nb - kb + 0.5, size=(n_draws, s))
    pc = rng.beta(kc + 0.5, nc - kc + 0.5, size=(n_draws, s))
    d = pc - pb
    if resample_scenarios:
        idx = rng.integers(0, s, size=(n_draws, s))
        d = np.take_along_axis(d, idx, axis=1)
    draws = d.mean(axis=1)
    lo = float(np.quantile(draws, alpha))
    hi = float(np.quantile(draws, 1 - alpha))
    point = float(np.mean(kc / nc - kb / nb))
    return Verdict(decide(lo, hi, margin), point, lo, hi, margin, alpha, s)


def aa_check(
    base: Runs,
    margin: float = 0.05,
    alpha: float = 0.05,
    repeats: int = 200,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Compare the baseline with itself: the noise floor of this particular measurement.

    Each repeat randomly splits every scenario's runs into two halves and runs the full
    comparison between them. Nothing differs between the halves, so any ``FAIL`` is a false
    alarm. The 95th percentile of |delta| is the size of difference that run-to-run noise
    alone produces at this sample size.
    """
    rng = rng or np.random.default_rng(0)
    sids = sorted(base.passes)
    if min(len(base.passes[s]) for s in sids) < 2:
        raise ValueError("A/A check needs >= 2 runs per scenario")
    fails = 0
    abs_deltas = []
    for _ in range(repeats):
        kb, nb, kc, nc = [], [], [], []
        for s in sids:
            arr = np.array(base.passes[s])
            perm = rng.permutation(len(arr))
            half = len(arr) // 2
            a, b = arr[perm[:half]], arr[perm[half:]]
            kb.append(a.sum())
            nb.append(len(a))
            kc.append(b.sum())
            nc.append(len(b))
        v = compare_counts(
            np.array(kb), np.array(nb), np.array(kc), np.array(nc),
            margin, alpha, n_draws=500, rng=rng,
        )
        fails += v.verdict == FAIL
        abs_deltas.append(abs(v.delta))
    return {
        "false_fail_rate": fails / repeats,
        "noise_floor_p95": float(np.quantile(abs_deltas, 0.95)),
        "repeats": repeats,
    }


# --------------------------------------------------------------------------- localisation
@dataclass
class ScenarioDiff:
    scenario_id: str
    base_rate: float
    cand_rate: float
    base_n: int
    cand_n: int
    p_adj: float

    @property
    def delta(self) -> float:
        return self.cand_rate - self.base_rate


def per_scenario(base: Runs, cand: Runs) -> list[ScenarioDiff]:
    """Which scenarios moved? Fisher exact test per scenario, Holm-corrected across the suite."""
    sids = sorted(set(base.passes) & set(cand.passes))
    rows, pvals = [], []
    for s in sids:
        b, c = base.passes[s], cand.passes[s]
        kb, nb, kc, nc = sum(b), len(b), sum(c), len(c)
        _, p = fisher_exact([[kc, nc - kc], [kb, nb - kb]])
        rows.append((s, kb / nb, kc / nc, nb, nc))
        pvals.append(float(p))
    adj = holm(pvals)
    return [
        ScenarioDiff(s, br, cr, nb, nc, a)
        for (s, br, cr, nb, nc), a in zip(rows, adj, strict=True)
    ]


def failure_patterns(base: Runs, cand: Runs) -> list[tuple[str, float, float]]:
    """Per check: fraction of runs failing it in baseline vs candidate, biggest increase first."""
    names = set(base.failed_checks) | set(cand.failed_checks)
    rows = [
        (n, base.failed_checks[n] / base.n_runs, cand.failed_checks[n] / cand.n_runs)
        for n in names
    ]
    return sorted(rows, key=lambda r: r[2] - r[1], reverse=True)


# --------------------------------------------------------------------------- top level
@dataclass
class Comparison:
    verdict: Verdict
    aa: dict[str, float] | None
    scenarios: list[ScenarioDiff]
    patterns: list[tuple[str, float, float]]
    base_version: str
    cand_version: str
    only_in_base: list[str]
    only_in_cand: list[str]


def compare_files(
    base_path: str | Path,
    cand_path: str | Path,
    margin: float = 0.05,
    alpha: float = 0.05,
    seed: int = 0,
    resample_scenarios: bool = False,
    run_aa: bool = True,
) -> Comparison:
    base, cand = load_runs(base_path), load_runs(cand_path)
    rng = np.random.default_rng(seed)
    common = sorted(set(base.passes) & set(cand.passes))
    if not common:
        raise ValueError("baseline and candidate share no scenarios")
    kb = np.array([sum(base.passes[s]) for s in common])
    nb = np.array([len(base.passes[s]) for s in common])
    kc = np.array([sum(cand.passes[s]) for s in common])
    nc = np.array([len(cand.passes[s]) for s in common])
    verdict = compare_counts(kb, nb, kc, nc, margin, alpha, rng=rng,
                             resample_scenarios=resample_scenarios)
    aa = None
    if run_aa and nb.min() >= 2:
        aa = aa_check(base, margin, alpha, rng=rng)
    return Comparison(
        verdict, aa, per_scenario(base, cand), failure_patterns(base, cand),
        base.version, cand.version,
        sorted(set(base.passes) - set(cand.passes)),
        sorted(set(cand.passes) - set(base.passes)),
    )
