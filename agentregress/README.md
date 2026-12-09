# agentregress — statistical regression testing for agentic workflows

An agent's output varies from run to run, so "the test passed once" says almost nothing,
and a prompt, model or tool change can quietly make it worse. `agentregress` runs each
scenario many times, checks the **whole trajectory** (which tools were called, in what
order, with what arguments) as well as the final answer, and decides **PASS / FAIL /
INCONCLUSIVE** with a confidence interval. Exit codes make it a CI gate.

The system under test is a **fictional flight-data triage agent** (read sensors, check
phase-dependent limits, look up fault procedures, raise a maintenance ticket). All limits,
fault codes and parameters are invented for the exercise; none relate to a real aircraft.

```
pip install -e ".[dev]"
pytest                                   # 46 tests
agentregress sim --version main --n 30 --out runs/base.jsonl --fresh
agentregress sim --version pr --regression severity_drift --strength 1 \
                 --n 30 --seed 1 --out runs/cand.jsonl --fresh
agentregress compare runs/base.jsonl runs/cand.jsonl --margin 0.05   # exit 0 / 1 / 3
```

---

## Verification status — read this first

| Component | Status |
|---|---|
| Statistics, checks, runner, CLI, avionics environment | **Built and tested** (46 tests, ruff clean). |
| Test suite quality | **Mutation-checked:** 8 planted faults in the harness, all 8 caught. |
| Decision rule's error rates | **Measured** by a planted-regression study (below), not assumed. |
| Ollama agent (`avionics/ollama_agent.py`) | **Never run against a real model.** Tested against a mock server that checks request construction, the tool loop, error feedback and answer parsing. It says nothing about how any real model behaves. |
| LLM judge (`Judge`, `ollama_grader`) | **Implemented, not validated.** A judge is itself a noisy measurement. |
| Results on real LLM agents | **None.** Every number below comes from a *simulated* agent. |

The simulated agent is a scripted stochastic policy that executes the **real environment
tools** and produces real traces, so the checks and statistics see exactly the data a live
agent would produce. It is *not* a model of how LLMs fail. It exists because validating a
regression detector requires knowing, in advance, how much worse the candidate really is;
with a real LLM that number is unknowable. To get real results, run
`scripts/run_ollama.py` (instructions inside).

---

## The decision rule

The user states a **margin**, the largest pass-rate drop they accept (default 5 points).
With an interval for the change in mean pass rate:

| Condition | Verdict | Exit |
|---|---|---:|
| lower bound above −margin | **PASS**: confidently no worse than the margin | 0 |
| upper bound below −margin | **FAIL**: confidently worse than the margin | 1 |
| otherwise | **INCONCLUSIVE**: run more samples | 3 |

`INCONCLUSIVE` is a first-class outcome. Rounding it to pass lets real regressions through;
rounding it to fail trains people to ignore the gate. The interval comes from Beta
(Jeffreys) posteriors on each scenario's true pass rate, so a scenario passing 20/20 is not
treated as having zero variance. The report also runs an **A/A check** (the baseline split
in half and compared with itself) to show the noise floor of the measurement.

## What the planted-regression study found

`scripts/power_study.py` plants known regressions, measures each one's true pass-rate drop
by brute force, then runs 400 mock experiments per cell at several runs-per-scenario
budgets `n`. Full tables: [`docs/power_study.md`](docs/power_study.md).

Baseline pass rate 88.1% over 16 scenarios, margin 5 points. Share of experiments ending in
FAIL / INCONCLUSIVE / PASS:

| planted regression | true drop | n=10 | n=40 | n=80 |
|---|---:|---|---|---|
| identical agent | 0.0 | 0 / 56 / 44 | 0 / 15 / 85 | 0 / 2 / 98 |
| severity_drift ×0.35 | −4.3 | 2 / 91 / 7 | 2 / 90 / 8 | 1 / 84 / 15 |
| dropped_verification ×0.25 | −9.6 | 23 / 76 / 1 | 70 / 30 / 0 | 90 / 10 / 0 |
| severity_drift ×1.0 | −11.2 | 40 / 60 / 0 | 93 / 7 / 0 | 100 / 0 / 0 |
| dropped_verification ×1.0 | −37.7 | 100 / 0 / 0 | 100 / 0 / 0 | 100 / 0 / 0 |

What this shows, and what it costs:

1. **It does not pass real regressions.** For every drop larger than the margin, a wrong
   PASS occurred in at most 1% of experiments at any `n`.
2. **It does not cry wolf.** Identical agents never produced a FAIL at any `n`; a drop
   inside the margin (−4.3) produced a FAIL in 1–2% of experiments, in line with the
   chosen alpha.
3. **The price is sample size.** Declaring "no worse than 5 points" takes about 80 runs per
   scenario (98% PASS on identical agents; 44% at n=10). With few runs the honest answer is
   INCONCLUSIVE. Detecting a ~10-point drop as FAIL needs roughly 40 runs per scenario.
4. **A naive single-run gate is far worse.** With one run per scenario, "fail if any
   scenario newly fails" fires on **82%** of comparisons between *identical* agents, and
   "fail if fewer scenarios pass" on **38%**.

Checked rather than assumed: the study draws per-scenario counts from Binomial(n, p). A
250-trial end-to-end re-run with the real simulator gave 38% FAIL against 40% from the
shortcut (z = −0.5) for the severity_drift ×1.0 case. (An earlier 60-trial check showed
25% vs 40%; that was sampling noise, which is why the check was enlarged.)

Only two regression families were studied (severity grading and skipped verification). The
simulator also implements five others (phase-blindness, tool-argument bugs,
over-triggering, ticket-before-verification ordering, step-count blowup) and they are
tested to lower the pass rate, but their detection power was not tabulated.

## Why trajectory checks matter

`test_ordering_regression_is_invisible_to_outcome_checks_only` plants an agent that raises
the maintenance ticket *before* checking limits. Its final answer is correct every time, so
an outcome-only test passes it; the `CalledBefore("get_limits", "create_maintenance_ticket")`
check catches it. In a safety-relevant workflow that ordering is the requirement.

## Design decisions

- **Per-run seeds are hash-derived** from (base seed, scenario id, sample index), so adding
  or reordering scenarios never changes another run's seed. A plain counter would silently
  re-randomise everything.
- **Runs append to JSONL and resume.** An interrupted overnight local-model sweep restarts
  where it stopped. One version per file, enforced on load.
- **An agent crash is a failed run, not a harness crash,** and the implicit
  `no_agent_error` check records it.
- **Ground truth is unreachable from the tools.** Scenario truth lives outside the
  environment object; a test asserts the agent cannot read it.
- **Every scenario is proven passable** by a test that builds an oracle trace for each, so a
  broken suite cannot masquerade as a broken agent.
- **Inference is over the fixed scenario suite** by default (`--resample-scenarios` widens
  it to "a new suite of similar tasks").

## Limitations

- **No real-LLM results.** See the table above. The first thing to do with this project is
  run `scripts/run_ollama.py` and look at what a real model does with `SYSTEM_STRICT`
  versus `SYSTEM_LOOSE`.
- **Samples must differ.** At temperature 0 a model returns the same trace every time, so
  `n` runs are one run and the intervals mean nothing. Use temperature above 0 for
  comparisons.
- **Independence is assumed** between runs. Shared caches, rate limiting or a stateful tool
  server would break it.
- **Pass/fail per run is binary.** A graded score would give more statistical power.
- **The baseline must be re-run** whenever the model, tools or scenarios change; comparing
  against a stale baseline conflates environment drift with regression.
- **Scenario difficulty in the simulator is synthetic.** Real failure modes cluster
  differently from independent coin flips.
- **The Ollama tool-calling format** was written from documentation and a mock; model
  support for tool calls varies, and a model without it will produce runs that fail every
  trajectory check.

## Layout

```
src/agentregress/
  core.py        Trace / Scenario / Agent protocol, hash-derived seeds
  checks.py      trajectory + outcome checks, optional Judge
  runner.py      resumable JSONL runner
  stats.py       Wilson, Holm, Jeffreys-Beta non-inferiority, A/A check, Fisher
  report.py      Markdown / JSON reports
  cli.py         run | sim | compare (exit codes 0 / 1 / 3)
  avionics/      environment, 16 scenarios, simulated agent, Ollama agent
scripts/         power_study.py, mutation_check.py, run_ollama.py
tests/           46 tests incl. mock-server tests for the Ollama loop
docs/            power_study.md / .json
.github/         CI: lint, tests, and a regression-gate demo job
```
