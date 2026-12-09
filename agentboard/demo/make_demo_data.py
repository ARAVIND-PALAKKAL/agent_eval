"""Generate SYNTHETIC demo runs in the agentregress JSONL format.

The numbers are invented to exercise the dashboard. They are not results from
any real model. Output: demo/runs/demo_strict.jsonl and demo_loose.jsonl.
"""
import json
import random
from pathlib import Path

SENSORS = {"EGT_1": ("degC", 612.0, 650), "OIL_PRESS_1": ("psi", 72.0, 110),
           "HYD_PRESS_A": ("psi", 3010.0, 3200), "BUS_VOLT_28V": ("V", 28.1, 30.5)}
SCENARIOS = {  # id: (pass probability strict, loose, typical failure)
    "nominal_cruise": (0.25, 0.08, "ticket_on_nominal"),
    "egt_exceedance": (0.60, 0.25, "wrong_severity"),
    "oil_pressure_low": (0.50, 0.17, "too_many_steps"),
    "sensor_fault_e102": (0.35, 0.08, "wrong_class"),
    "hydraulic_leak": (0.55, 0.17, "wrong_severity"),
    "bus_undervoltage": (0.70, 0.33, "run_error"),
}
TRIALS = 12


def calls(extra_lookups=0, bad_ticket=False):
    out = [{"name": "get_flight_phase", "args": {}, "result": {"phase": "cruise"}, "error": None}]
    for sid, (unit, val, _) in SENSORS.items():
        out.append({"name": "read_sensor", "args": {"sensor_id": sid},
                    "result": {"sensor_id": sid, "value": val, "unit": unit}, "error": None})
    for sid, (unit, _, mx) in SENSORS.items():
        out.append({"name": "get_limits", "args": {"parameter": sid},
                    "result": {"parameter": sid, "unit": unit, "min": None, "max": mx}, "error": None})
    for _ in range(extra_lookups):
        out.append({"name": "lookup_fault_procedure", "args": {"code": "E102"},
                    "result": {"code": "E102", "title": "Sensor signal disagreement or drift"}, "error": None})
    if bad_ticket:
        out.append({"name": "create_maintenance_ticket",
                    "args": {"severity": "none", "summary": "Nominal"}, "result": None,
                    "error": "severity must be one of ['low', 'medium', 'high', 'critical'], got 'none'"})
    return out


def make_row(rng, sid, passed, mode):
    final = '{"classification": "nominal", "severity": "none", "ticket_created": false}'
    row = {"scenario_id": sid, "details": {}, "trace": {"calls": calls(), "raw_final": final, "error": None}}
    if passed:
        return row
    if mode == "ticket_on_nominal":
        row["details"] = {"not_called:create_maintenance_ticket": "create_maintenance_ticket must not be called here",
                          "no_tool_errors": "1 failed call(s), first: create_maintenance_ticket: severity must be one of ['low', 'medium', 'high', 'critical'], got 'none'"}
        row["trace"]["calls"] = calls(extra_lookups=2, bad_ticket=True)
    elif mode == "wrong_severity":
        row["details"] = {"final:severity": "severity='medium', expected 'high'"}
        row["trace"]["raw_final"] = '{"classification": "exceedance", "severity": "medium", "ticket_created": true}'
    elif mode == "too_many_steps":
        n = rng.randint(3, 5)
        row["details"] = {"max_steps:10": f"{9 + n} tool calls > 10"}
        row["trace"]["calls"] = calls(extra_lookups=n)
    elif mode == "wrong_class":
        row["details"] = {"final:classification": "classification='exceedance', expected 'sensor_fault'"}
        row["trace"]["raw_final"] = '{"classification": "exceedance", "severity": "low", "ticket_created": true}'
    elif mode == "run_error":
        row["trace"]["error"] = "request to model timed out after 60 s"
        row["trace"]["raw_final"] = ""
        row["trace"]["calls"] = calls()[:4]
    return row


def main():
    out = Path(__file__).parent / "runs"
    out.mkdir(exist_ok=True)
    for name, idx in (("demo_strict", 0), ("demo_loose", 1)):
        rng = random.Random(2026 + idx)
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for sid, probs in SCENARIOS.items():
                for _ in range(TRIALS):
                    ok = rng.random() < probs[idx]
                    mode = probs[2] if rng.random() < 0.75 else rng.choice(["wrong_severity", "too_many_steps"])
                    fh.write(json.dumps(make_row(rng, sid, ok, mode)) + "\n")
    print("wrote", sorted(p.name for p in out.glob("*.jsonl")))


if __name__ == "__main__":
    main()
