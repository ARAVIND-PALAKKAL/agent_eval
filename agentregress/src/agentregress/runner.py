"""Run an agent over a scenario suite N times each and append results to a JSONL file.

The file is the unit of comparison: ``compare`` takes two of them. Runs are appended as
they finish, so an interrupted run (an overnight local-model sweep, say) resumes where it
stopped instead of starting again.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .checks import score
from .core import Agent, Scenario, Trace, derive_seed


def _record(scenario: Scenario, trace: Trace) -> dict[str, Any]:
    results = score(scenario, trace)
    return {
        "scenario_id": scenario.id,
        "version": trace.version,
        "sample_idx": trace.sample_idx,
        "passed": all(r.passed for r in results),
        "failed_checks": [r.name for r in results if not r.passed],
        "details": {r.name: r.detail for r in results if not r.passed},
        "steps": trace.steps,
        "trace": trace.to_dict(),
    }


def load_done(path: Path) -> set[tuple[str, str, int]]:
    done: set[tuple[str, str, int]] = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                done.add((r["scenario_id"], r["version"], int(r["sample_idx"])))
    return done


def run_suite(
    agent: Agent,
    scenarios: Iterable[Scenario],
    n: int,
    out_path: str | Path,
    base_seed: int = 0,
    resume: bool = True,
) -> int:
    """Run ``n`` samples per scenario. Returns the number of runs actually executed."""
    if n < 1:
        raise ValueError("n must be >= 1")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out) if resume else set()
    if not resume and out.exists():
        out.unlink()

    executed = 0
    with out.open("a") as f:
        for sc in scenarios:
            for i in range(n):
                if (sc.id, agent.version, i) in done:
                    continue
                seed = derive_seed(base_seed, sc.id, i)
                try:
                    trace = agent.run(sc, seed)
                except Exception as exc:  # an agent crash is a failed run, not a harness crash
                    err = f"{type(exc).__name__}: {exc}"
                    trace = Trace(sc.id, agent.version, i, seed, error=err)
                trace.sample_idx = i
                trace.seed = seed
                f.write(json.dumps(_record(sc, trace)) + "\n")
                f.flush()
                executed += 1
    return executed
