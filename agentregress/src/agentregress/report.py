"""Render a Comparison as Markdown (for CI summaries and PR comments) or JSON."""

from __future__ import annotations

from typing import Any

from .stats import FAIL, INCONCLUSIVE, PASS, Comparison

_ICON = {PASS: "PASS", FAIL: "FAIL", INCONCLUSIVE: "INCONCLUSIVE"}

_MEANING = {
    PASS: "The candidate is confidently no worse than the baseline by more than the margin.",
    FAIL: "The candidate is confidently worse than the baseline by more than the margin.",
    INCONCLUSIVE: (
        "The data cannot separate a real drop from run-to-run noise. "
        "Run more samples per scenario before deciding."
    ),
}


def to_dict(c: Comparison) -> dict[str, Any]:
    return {
        "verdict": c.verdict.to_dict(),
        "aa": c.aa,
        "baseline": c.base_version,
        "candidate": c.cand_version,
        "scenarios": [
            {"id": s.scenario_id, "base": s.base_rate, "cand": s.cand_rate, "p_adj": s.p_adj}
            for s in c.scenarios
        ],
        "failure_patterns": [{"check": n, "base": b, "cand": k} for n, b, k in c.patterns],
        "only_in_baseline": c.only_in_base,
        "only_in_candidate": c.only_in_cand,
    }


def to_markdown(c: Comparison, top: int = 8) -> str:
    v = c.verdict
    out = [
        f"## Regression check: `{c.base_version}` -> `{c.cand_version}`",
        "",
        f"**Verdict: {_ICON[v.verdict]}**  ",
        _MEANING[v.verdict],
        "",
        f"- Mean pass-rate change: **{v.delta * 100:+.1f} points** over {v.n_scenarios} scenarios",
        f"- {int((1 - 2 * v.alpha) * 100)}% interval: "
        f"[{v.ci_low * 100:+.1f}, {v.ci_high * 100:+.1f}] points",
        f"- Accepted margin: {v.margin * 100:.1f} points",
    ]
    if c.aa:
        out += [
            f"- Noise floor (baseline split in half, so each side has half the samples "
            f"and the figure is conservative): chance alone moves the mean pass rate by up "
            f"to {c.aa['noise_floor_p95'] * 100:.1f} points; false-FAIL rate "
            f"{c.aa['false_fail_rate'] * 100:.1f}% over {c.aa['repeats']} random splits",
        ]
    if c.only_in_base or c.only_in_cand:
        out += ["", f"> Scenarios not compared: baseline-only {c.only_in_base}, "
                    f"candidate-only {c.only_in_cand}"]

    moved = sorted((s for s in c.scenarios if s.delta != 0), key=lambda s: s.delta)[:top]
    if moved:
        out += ["", "### Scenarios that moved", "",
                "| scenario | baseline | candidate | change | adj. p |",
                "|---|---:|---:|---:|---:|"]
        for s in moved:
            flag = " *" if s.p_adj < 0.05 and s.delta < 0 else ""
            out.append(
                f"| {s.scenario_id}{flag} | {s.base_rate * 100:.0f}% | {s.cand_rate * 100:.0f}% "
                f"| {s.delta * 100:+.0f} | {s.p_adj:.3f} |"
            )
        out.append("\n`*` = significant after Holm correction across the suite.")

    pats = [p for p in c.patterns if p[2] > p[1]][:top]
    if pats:
        out += ["", "### Checks failing more often", "",
                "| check | baseline | candidate |", "|---|---:|---:|"]
        out += [f"| `{n}` | {b * 100:.1f}% | {k * 100:.1f}% |" for n, b, k in pats]
    return "\n".join(out) + "\n"
