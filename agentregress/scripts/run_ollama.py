"""Produce real baseline / candidate runs against a local Ollama model.

    ollama pull qwen2.5:7b            # any model that supports tool calling
    python scripts/run_ollama.py --model qwen2.5:7b --n 10
    agentregress compare runs/strict.jsonl runs/loose.jsonl --margin 0.05

``strict`` and ``loose`` differ only in the system prompt (see ollama_agent.py), so any
difference in pass rate is attributable to the prompt change -- a real, unplanted
regression test. Runs are appended and resumable: stop and restart freely.
"""

import argparse

from agentregress.avionics.ollama_agent import SYSTEM_LOOSE, SYSTEM_STRICT, OllamaAgent
from agentregress.avionics.scenarios import build_scenarios
from agentregress.runner import run_suite


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--n", type=int, default=10, help="runs per scenario per version")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    scenarios = build_scenarios()
    for version, prompt in (("strict", SYSTEM_STRICT), ("loose", SYSTEM_LOOSE)):
        agent = OllamaAgent(version, a.model, prompt, a.host, a.temperature)
        ran = run_suite(agent, scenarios, a.n, f"{a.out}/{version}.jsonl", base_seed=a.seed)
        print(f"{version}: executed {ran} new runs -> {a.out}/{version}.jsonl")


if __name__ == "__main__":
    main()
