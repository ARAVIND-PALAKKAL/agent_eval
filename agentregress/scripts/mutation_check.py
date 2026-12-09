"""Mutation-test the harness itself: plant a fault, confirm the test suite notices, revert.

A regression detector whose own tests cannot fail is not trustworthy. Each mutation below
is a plausible bug (a flipped comparison, a dropped correction, a sign error). The script
applies one at a time, runs pytest, and reports whether the suite caught it. The original
source is always restored, even on error.

    python scripts/mutation_check.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "agentregress"

MUTATIONS = [
    ("stats.py", "non-inferiority bound uses +margin instead of -margin",
     "if ci_low > -margin:", "if ci_low > margin:"),
    ("stats.py", "delta computed as baseline - candidate (sign error)",
     "d = pc - pb", "d = pb - pc"),
    ("stats.py", "Holm correction loses its monotonic step-down",
     "running = max(running, (m - rank) * pvalues[i])",
     "running = (m - rank) * pvalues[i]"),
    ("stats.py", "Jeffreys prior replaced by raw counts (zero variance at 0%/100%)",
     "pc = rng.beta(kc + 0.5, nc - kc + 0.5, size=(n_draws, s))",
     "pc = rng.beta(kc + 1e-9, nc - kc + 1e-9, size=(n_draws, s))"),
    ("checks.py", "ordering check reversed (ticket-before-limits passes)",
     "if names.index(self.first) < names.index(self.then):",
     "if names.index(self.first) > names.index(self.then):"),
    ("core.py", "per-run seed ignores the scenario id",
     'f"{base_seed}|{scenario_id}|{sample_idx}"', 'f"{base_seed}|{sample_idx}"'),
    ("runner.py", "resume re-runs completed samples",
     "if (sc.id, agent.version, i) in done:", "if False:"),
    ("avionics/env.py", "limits ignore the flight phase",
     "lo, hi = spec[self.phase] if isinstance(spec, dict) else spec",
     'lo, hi = spec["cruise"] if isinstance(spec, dict) else spec'),
]


def pytest_passes() -> bool:
    r = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q"], cwd=ROOT,
                       capture_output=True, text=True)
    return r.returncode == 0


def main() -> int:
    if not pytest_passes():
        print("baseline test suite is not green; fix that first")
        return 2
    missed = []
    for rel, label, old, new in MUTATIONS:
        path = SRC / rel
        original = path.read_text()
        if old not in original:
            print(f"SKIP   {label}: pattern not found in {rel}")
            missed.append(label)
            continue
        try:
            path.write_text(original.replace(old, new, 1))
            caught = not pytest_passes()
        finally:
            path.write_text(original)
        print(f"{'CAUGHT' if caught else 'MISSED'} {label}")
        if not caught:
            missed.append(label)
    print(f"\n{len(MUTATIONS) - len(missed)}/{len(MUTATIONS)} planted faults caught")
    return 1 if missed else 0


if __name__ == "__main__":
    raise SystemExit(main())
