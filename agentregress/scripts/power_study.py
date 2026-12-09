"""Planted-regression study: how often does the harness get the verdict right?

For each planted regression the *true* pass-rate drop is measured by brute force (many
simulated runs per scenario). Then, for each runs-per-scenario budget n, repeated mock
experiments draw n runs per scenario from baseline and candidate and ask the harness for a
verdict. Because runs are independent Bernoulli trials, drawing per-scenario counts from
Binomial(n, p_true) is statistically identical to running the simulator n times; this is
checked end-to-end on a subset at the bottom of the script.

Run:  python scripts/power_study.py            (about a minute and a half)
Writes docs/power_study.md and docs/power_study.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from agentregress.avionics.scenarios import build_scenarios
from agentregress.avionics.sim_agent import Policy, SimulatedTriageAgent, degrade
from agentregress.checks import score
from agentregress.core import derive_seed
from agentregress.stats import FAIL, INCONCLUSIVE, PASS, compare_counts

MARGIN, ALPHA = 0.05, 0.05
NS = (5, 10, 20, 40, 80)
TRIALS = 400
TRUE_RUNS = 1500  # runs per scenario to measure each configuration's true pass rates

CONFIGS = [
    ("identical agent", None, 0.0),
    ("severity_drift x0.15", "severity_drift", 0.15),
    ("severity_drift x0.35", "severity_drift", 0.35),
    ("severity_drift x1.0", "severity_drift", 1.0),
    ("dropped_verification x0.25", "dropped_verification", 0.25),
    ("dropped_verification x1.0", "dropped_verification", 1.0),
]

SCEN = build_scenarios()


def policy_for(reg: str | None, strength: float) -> Policy:
    return degrade(Policy(), reg, strength) if reg else Policy()


def true_rates(policy: Policy, runs: int, tag: str) -> np.ndarray:
    ag = SimulatedTriageAgent(tag, policy)
    out = []
    for sc in SCEN:
        ok = sum(
            all(r.passed for r in score(sc, ag.run(sc, derive_seed(99, sc.id, i))))
            for i in range(runs)
        )
        out.append(ok / runs)
    return np.array(out)


def passes(agent, sc, seed_base: int, n: int) -> int:
    """Number of passing runs out of ``n`` for one scenario, using the real simulator."""
    return sum(
        all(r.passed for r in score(sc, agent.run(sc, derive_seed(seed_base, sc.id, i))))
        for i in range(n)
    )


def verdict_rates(pb, pc, n, trials, rng):
    tally = {PASS: 0, FAIL: 0, INCONCLUSIVE: 0}
    naive_any = naive_mean = 0
    s = len(pb)
    for _ in range(trials):
        kb, kc = rng.binomial(n, pb), rng.binomial(n, pc)
        v = compare_counts(kb, np.full(s, n), kc, np.full(s, n), MARGIN, ALPHA,
                           n_draws=1500, rng=rng)
        tally[v.verdict] += 1
        # naive single-run gates, evaluated on one run per scenario
        b1, c1 = rng.binomial(1, pb), rng.binomial(1, pc)
        naive_any += bool(np.any((b1 == 1) & (c1 == 0)))
        naive_mean += c1.sum() < b1.sum()
    return ({k: v / trials for k, v in tally.items()},
            naive_any / trials, naive_mean / trials)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(2024)
    base_p = true_rates(Policy(), TRUE_RUNS, "base")
    print(f"baseline mean pass rate {base_p.mean():.3f}  ({time.time() - t0:.0f}s)")

    results = []
    for name, reg, strength in CONFIGS:
        pc = base_p if reg is None else true_rates(policy_for(reg, strength), TRUE_RUNS, name)
        drop = float(pc.mean() - base_p.mean())
        row = {"name": name, "true_drop": drop, "by_n": {}}
        for n in NS:
            rates, naive_any, naive_mean = verdict_rates(base_p, pc, n, TRIALS, rng)
            row["by_n"][n] = {**rates, "naive_any_new_failure": naive_any,
                              "naive_mean_lower": naive_mean}
        results.append(row)
        print(f"{name:30s} true drop {100 * drop:6.1f} pts  ({time.time() - t0:.0f}s)")

    # --- end-to-end check of the Binomial shortcut: real simulator runs -----------------
    check = []
    n_check, trials_check = 10, 250
    for name, reg, strength in (CONFIGS[0], CONFIGS[3]):
        agb = SimulatedTriageAgent("b", Policy())
        agc = SimulatedTriageAgent("c", policy_for(reg, strength))
        tally = {PASS: 0, FAIL: 0, INCONCLUSIVE: 0}
        for t in range(trials_check):
            kb, kc = [], []
            for sc in SCEN:
                kb.append(passes(agb, sc, t, n_check))
                kc.append(passes(agc, sc, t + 7777, n_check))
            s = len(SCEN)
            v = compare_counts(np.array(kb), np.full(s, n_check), np.array(kc),
                               np.full(s, n_check), MARGIN, ALPHA, n_draws=1500, rng=rng)
            tally[v.verdict] += 1
        sim_rates = {k: v / trials_check for k, v in tally.items()}
        row = next(r for r in results if r["name"] == name)
        check.append({"name": name, "n": n_check, "trials": trials_check,
                      "end_to_end": sim_rates, "shortcut": {k: row["by_n"][n_check][k]
                                                              for k in (PASS, FAIL, INCONCLUSIVE)}})
        print("end-to-end check", name, sim_rates)

    doc = Path(__file__).resolve().parents[1] / "docs"
    doc.mkdir(exist_ok=True)
    (doc / "power_study.json").write_text(json.dumps(
        {"margin": MARGIN, "alpha": ALPHA, "trials": TRIALS,
         "baseline_pass_rate": float(base_p.mean()),
         "results": results, "shortcut_check": check}, indent=2))
    (doc / "power_study.md").write_text(render(base_p.mean(), results, check))
    print(f"done in {time.time() - t0:.0f}s")


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def render(base: float, results, check) -> str:
    o = [
        "# Planted-regression study",
        "",
        f"Baseline pass rate {100 * base:.1f}%, 16 scenarios, margin {100 * MARGIN:.0f} points, "
        f"one-sided alpha {ALPHA}, {TRIALS} mock experiments per cell. "
        "Cells show the share of experiments ending in **FAIL / INCONCLUSIVE / PASS**.",
        "",
        "A drop smaller than the margin is *acceptable*, so FAIL there is a false alarm; "
        "a drop larger than the margin is a real regression, so PASS there is a miss.",
        "",
        "| planted regression | true drop | " + " | ".join(f"n={n}" for n in NS) + " |",
        "|---|---:|" + "---:|" * len(NS),
    ]
    for r in results:
        cells = []
        for n in NS:
            c = r["by_n"][n]
            cells.append(f"{pct(c[FAIL])} / {pct(c[INCONCLUSIVE])} / {pct(c[PASS])}")
        o.append(f"| {r['name']} | {100 * r['true_drop']:.1f} pts | " + " | ".join(cells) + " |")
    o += ["", "n = runs per scenario, per version.", "",
          "## Compared with a naive single-run gate", "",
          "One run per scenario, fail if the candidate is worse. Same mock experiments.", "",
          "| planted regression | true drop | fails if any scenario newly fails | "
          "fails if fewer scenarios pass |", "|---|---:|---:|---:|"]
    for r in results:
        c = r["by_n"][NS[0]]
        o.append(f"| {r['name']} | {100 * r['true_drop']:.1f} pts | "
                 f"{pct(c['naive_any_new_failure'])} | {pct(c['naive_mean_lower'])} |")
    o += ["", "## Does the Binomial shortcut match the real simulator?", "",
          "The grid above draws per-scenario counts from Binomial(n, p). A subset was re-run "
          "with the real simulator end to end. z is a two-proportion test on the FAIL share "
          f"(simulator trials vs {TRIALS} shortcut trials); |z| above about 2 would mean the "
          "shortcut is not equivalent.", "",
          "| configuration | n | trials | simulator FAIL/INC/PASS | shortcut FAIL/INC/PASS | z |",
          "|---|---:|---:|---|---|---:|"]
    for c in check:
        a, b = c["end_to_end"], c["shortcut"]
        p1, p2, n1, n2 = a[FAIL], b[FAIL], c["trials"], TRIALS
        pool = (p1 * n1 + p2 * n2) / (n1 + n2)
        se = (pool * (1 - pool) * (1 / n1 + 1 / n2)) ** 0.5
        z = (p1 - p2) / se if se > 0 else 0.0
        o.append(f"| {c['name']} | {c['n']} | {c['trials']} | "
                 f"{pct(a[FAIL])} / {pct(a[INCONCLUSIVE])} / {pct(a[PASS])} | "
                 f"{pct(b[FAIL])} / {pct(b[INCONCLUSIVE])} / {pct(b[PASS])} | {z:+.1f} |")
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    main()
