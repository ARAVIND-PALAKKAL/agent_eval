# agent-eval

Three tools for the same problem: **an agent's output changes from run to run, so one
passing test tells you almost nothing, and a prompt, model or tool change can quietly make
it worse without anyone noticing.**

```
  your agent
      |
      v
+---------------+     runs/*.jsonl     +--------------+
|  agentregress |--------------------->|  agentboard  |   a person looks at one run:
|  runs trials  |          |           |  dashboard   |   where does it fail, and what
|  N times each |          |           +--------------+   exactly did the agent do?
+---------------+          |
                           |           +--------------+
                           +---------->|   agentci    |   a machine decides: is this
                                       |   CI gate    |   PR worse than main?
                                       +--------------+
```

Run files are the interface. Anything that writes the JSONL format works with all three.

| | What it is | Stack | Tests |
|---|---|---|---|
| [`agentregress/`](agentregress) | Runs each scenario many times, checks the whole trajectory (which tools, in what order, with what arguments) as well as the final answer, and returns PASS / FAIL / INCONCLUSIVE with a confidence interval. Exit codes make it a CI gate. | Python, CLI | 46 |
| [`agentboard/`](agentboard) | Web dashboard over the run files: pass rates with intervals, where it fails, and the full tool trace of any single failing trial. | Python, Flask, plain JS | 19 + 13 browser checks |
| [`agentci/`](agentci) | A minimal hosted version of the same verdict: upload two run files, get PASS / FAIL / INCONCLUSIVE per scenario. | Node, Vercel | 5 |

## The idea they share

A margin, stated up front: the largest drop in pass rate you are willing to accept. Then an
interval on the *change* in pass rate, and three outcomes rather than two:

| | |
|---|---|
| **PASS** | confidently no worse than the margin |
| **FAIL** | confidently worse than the margin |
| **INCONCLUSIVE** | not enough evidence either way, run more trials |

`INCONCLUSIVE` is the point. Rounding it to pass lets real regressions through; rounding it
to fail trains people to ignore the gate.

## Quick start

```bash
cd agentregress
pip install -e ".[dev]"
pytest                                                    # 46 tests
agentregress sim --version main --n 30 --out runs/base.jsonl --fresh
agentregress sim --version pr --regression severity_drift --strength 1 \
                 --n 30 --seed 1 --out runs/cand.jsonl --fresh
agentregress compare runs/base.jsonl runs/cand.jsonl --margin 0.05
```

Then look at the same runs in the dashboard:

```bash
cd ../agentboard
pip install -r requirements.txt
python app.py --runs ../agentregress/runs
```

## What is not claimed

Every number produced by these tools in this repository comes from a **simulated** agent
and **synthetic** data. The agent under test is a fictional flight-data triage agent; its
limits, fault codes and parameters are invented and relate to no real aircraft.

The simulator exists for a specific reason: validating a regression detector means knowing
in advance how much worse the candidate really is, and with a real LLM that number is
unknowable. Nothing here has been run against a real model. Each project's own README
states exactly what has and has not been verified, and those tables are worth reading
before trusting anything.

## Licence

MIT.
