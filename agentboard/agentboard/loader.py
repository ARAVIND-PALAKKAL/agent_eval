"""Read agentregress run files (JSONL, one trial per line) and summarise them.

Assumed row shape, taken from real runs:
  scenario_id : str
  details     : dict  - one entry per FAILED check (check name -> message).
                        An empty or missing dict means every check passed.
  trace       : dict  - {"calls": [{"name", "args", "result", "error"}],
                         "raw_final": str, "error": str | None}
An optional boolean "passed" overrides the details-based verdict.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion. Returns (0, 1) when n == 0."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def trial_status(row: dict) -> str:
    """'error' if the run itself broke, else 'pass' / 'fail'."""
    if (row.get("trace") or {}).get("error"):
        return "error"
    if "passed" in row:
        return "pass" if row["passed"] else "fail"
    return "fail" if row.get("details") else "pass"


def load_run(path: Path) -> tuple[list[dict], int]:
    """Return (rows, skipped_line_count). Bad lines are skipped, not fatal."""
    rows, skipped = [], 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if not isinstance(row, dict) or "scenario_id" not in row:
                skipped += 1
                continue
            rows.append(row)
    return rows, skipped


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n if n else None), "lo": lo, "hi": hi}


def summarise(rows: list[dict], skipped: int = 0) -> dict:
    statuses = [trial_status(r) for r in rows]
    counts = Counter(statuses)
    by_scn: dict[str, Counter] = {}
    for r, s in zip(rows, statuses):
        by_scn.setdefault(r["scenario_id"], Counter())[s] += 1
    scenarios = []
    for sid, c in by_scn.items():
        n = sum(c.values())
        scenarios.append({"scenario_id": sid, "pass": c["pass"], "fail": c["fail"],
                          "error": c["error"], **_rate(c["pass"], n)})
    scenarios.sort(key=lambda s: (s["rate"], s["scenario_id"]))  # worst first
    checks = Counter()
    for r in rows:
        for name in (r.get("details") or {}):
            checks[name] += 1
    return {
        "trials": len(rows), "skipped_lines": skipped,
        "pass": counts["pass"], "fail": counts["fail"], "error": counts["error"],
        "overall": _rate(counts["pass"], len(rows)),
        "scenarios": scenarios,
        "check_failures": [{"check": k, "count": v} for k, v in checks.most_common()],
    }


def trial_list(rows: list[dict], scenario: str | None = None,
               status: str | None = None) -> list[dict]:
    out = []
    for i, r in enumerate(rows):
        s = trial_status(r)
        if scenario and r["scenario_id"] != scenario:
            continue
        if status and s != status:
            continue
        calls = (r.get("trace") or {}).get("calls") or []
        out.append({"index": i, "scenario_id": r["scenario_id"], "status": s,
                    "failed_checks": len(r.get("details") or {}), "calls": len(calls)})
    return out


def compare(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """Per-scenario pass rates for two runs. 'verdict' compares 95% intervals.

    This is a quick visual aid, NOT a significance test: non-overlapping
    intervals are a conservative signal, overlapping ones are inconclusive.
    """
    a, b = summarise(rows_a), summarise(rows_b)
    ia = {s["scenario_id"]: s for s in a["scenarios"]}
    ib = {s["scenario_id"]: s for s in b["scenarios"]}
    out = []
    for sid in sorted(set(ia) | set(ib)):
        sa, sb = ia.get(sid), ib.get(sid)
        verdict = "only_one"
        if sa and sb and sa["n"] and sb["n"]:
            if sb["hi"] < sa["lo"]:
                verdict = "lower"
            elif sb["lo"] > sa["hi"]:
                verdict = "higher"
            else:
                verdict = "unclear"
        out.append({"scenario_id": sid, "a": sa, "b": sb, "verdict": verdict})
    order = {"lower": 0, "higher": 1, "unclear": 2, "only_one": 3}
    out.sort(key=lambda r: (order[r["verdict"]], r["scenario_id"]))
    return {"overall_a": a["overall"], "overall_b": b["overall"], "scenarios": out}
