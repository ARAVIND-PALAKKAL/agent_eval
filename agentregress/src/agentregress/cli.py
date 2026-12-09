"""Command line: ``agentregress run | sim | compare``.

``compare`` exit codes are the CI contract:
    0  PASS           confidently no worse than the margin
    1  FAIL           confidently worse than the margin
    3  INCONCLUSIVE   not enough data to tell (use --inconclusive-fails to treat as FAIL)
(2 is reserved for argparse usage errors.)
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from .report import to_dict, to_markdown
from .runner import run_suite
from .stats import FAIL, INCONCLUSIVE, PASS, compare_files

EXIT = {PASS: 0, FAIL: 1, INCONCLUSIVE: 3}


def _load(spec: str):
    """Resolve ``package.module:attribute`` and call it."""
    mod, _, attr = spec.partition(":")
    if not attr:
        raise SystemExit(f"expected module:callable, got {spec!r}")
    return getattr(importlib.import_module(mod), attr)()


def _cmd_run(a: argparse.Namespace) -> int:
    agent, scenarios = _load(a.agent), _load(a.scenarios)
    ran = run_suite(agent, scenarios, a.n, a.out, a.seed, resume=not a.fresh)
    print(f"executed {ran} runs -> {a.out}")
    return 0


def _cmd_sim(a: argparse.Namespace) -> int:
    from .avionics.scenarios import build_scenarios
    from .avionics.sim_agent import Policy, SimulatedTriageAgent, degrade

    policy = Policy()
    if a.regression:
        policy = degrade(policy, a.regression, a.strength)
    agent = SimulatedTriageAgent(a.version, policy)
    ran = run_suite(agent, build_scenarios(), a.n, a.out, a.seed, resume=not a.fresh)
    print(f"executed {ran} simulated runs -> {a.out}")
    return 0


def _cmd_compare(a: argparse.Namespace) -> int:
    try:
        c = compare_files(a.baseline, a.candidate, a.margin, a.alpha, a.seed,
                          a.resample_scenarios, run_aa=not a.no_aa)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    md = to_markdown(c)
    print(md)
    if a.markdown:
        Path(a.markdown).write_text(md)
    if a.json:
        Path(a.json).write_text(json.dumps(to_dict(c), indent=2))
    code = EXIT[c.verdict.verdict]
    if code == EXIT[INCONCLUSIVE] and a.inconclusive_fails:
        return EXIT[FAIL]
    return code


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agentregress", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run any agent over any scenario suite")
    r.add_argument("--agent", required=True, help="module:factory returning an Agent")
    r.add_argument("--scenarios", required=True, help="module:factory returning scenarios")
    r.add_argument("--n", type=int, default=10)
    r.add_argument("--out", required=True)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--fresh", action="store_true", help="discard an existing output file")
    r.set_defaults(fn=_cmd_run)

    s = sub.add_parser("sim", help="run the simulated avionics agent (optionally degraded)")
    s.add_argument("--version", required=True)
    s.add_argument("--regression", choices=sorted(_regressions()), help="plant a regression")
    s.add_argument("--strength", type=float, default=1.0)
    s.add_argument("--n", type=int, default=10)
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--fresh", action="store_true")
    s.set_defaults(fn=_cmd_sim)

    c = sub.add_parser("compare", help="decide whether candidate regressed against baseline")
    c.add_argument("baseline")
    c.add_argument("candidate")
    c.add_argument("--margin", type=float, default=0.05, help="max acceptable drop, as a fraction")
    c.add_argument("--alpha", type=float, default=0.05, help="one-sided error per tail")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--resample-scenarios", action="store_true")
    c.add_argument("--no-aa", action="store_true", help="skip the baseline-vs-itself check")
    c.add_argument("--markdown", help="also write the report here")
    c.add_argument("--json", help="also write a JSON report here")
    c.add_argument("--inconclusive-fails", action="store_true")
    c.set_defaults(fn=_cmd_compare)

    a = p.parse_args(argv)
    return a.fn(a)


def _regressions() -> list[str]:
    from .avionics.sim_agent import REGRESSIONS
    return list(REGRESSIONS)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
