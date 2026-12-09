"""Mock-server tests: verify request construction, the tool loop and answer parsing.

They do NOT show how any real model behaves; that is stated in ollama_agent.py and the
README, and is the reason these are called mock tests.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agentregress.avionics.ollama_agent import SYSTEM_STRICT, OllamaAgent, parse_final
from agentregress.avionics.scenarios import build_scenarios
from agentregress.checks import score


def _serve(script):
    """Serve ``script(request_body, turn_index) -> message dict`` on a free port."""
    seen: list[dict] = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            msg = script(body, len(seen) - 1)
            out = json.dumps({"message": msg, "done": True}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}", seen


def _tc(name, **args):
    return {"function": {"name": name, "arguments": args}}


@pytest.fixture
def nominal():
    return next(s for s in build_scenarios() if s.id == "nominal_cruise")


def test_parse_final_handles_fences_and_prose():
    assert parse_final('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_final("no json here") is None
    assert parse_final("{broken") is None
    assert parse_final("[1, 2]") is None


def test_full_loop_produces_passing_trace(nominal):
    plan = [
        [_tc("get_flight_phase")],
        [_tc("read_sensor", sensor_id=s) for s in nominal.env["inspect"]],
        [_tc("get_limits", parameter=s) for s in nominal.env["inspect"]],
    ]

    def script(body, i):
        if i < len(plan):
            return {"role": "assistant", "content": "", "tool_calls": plan[i]}
        return {"role": "assistant", "content": '```json\n{"classification": "nominal", '
                '"severity": "none", "ticket_created": false, "summary": "ok"}\n```'}

    srv, host, seen = _serve(script)
    try:
        trace = OllamaAgent("v", "m", SYSTEM_STRICT, host).run(nominal, seed=42)
    finally:
        srv.shutdown()

    assert trace.error is None
    assert trace.tool_names[0] == "get_flight_phase"
    assert all(r.passed for r in score(nominal, trace)), [
        r for r in score(nominal, trace) if not r.passed]
    # request construction
    first = seen[0]
    assert first["stream"] is False and first["options"]["seed"] == 42
    assert {t["function"]["name"] for t in first["tools"]} >= {"read_sensor", "get_limits"}
    assert first["messages"][0]["role"] == "system"
    # tool results were fed back to the model
    assert any(m["role"] == "tool" for m in seen[-1]["messages"])


def test_tool_errors_are_returned_to_the_model_and_recorded(nominal):
    def script(body, i):
        if i == 0:
            return {"role": "assistant", "content": "",
                    "tool_calls": [_tc("read_sensor", sensor_id="egt_1")]}
        return {"role": "assistant", "content": "{}"}

    srv, host, seen = _serve(script)
    try:
        trace = OllamaAgent("v", "m", "sys", host).run(nominal, 1)
    finally:
        srv.shutdown()
    assert trace.calls[0].error and "unknown sensor" in trace.calls[0].error
    tool_msg = [m for m in seen[1]["messages"] if m["role"] == "tool"][0]
    assert "error" in json.loads(tool_msg["content"])


def test_string_arguments_are_decoded(nominal):
    def script(body, i):
        if i == 0:
            return {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "read_sensor",
                              "arguments": json.dumps({"sensor_id": "EGT_1"})}}]}
        return {"role": "assistant", "content": "{}"}

    srv, host, _ = _serve(script)
    try:
        trace = OllamaAgent("v", "m", "sys", host).run(nominal, 1)
    finally:
        srv.shutdown()
    assert trace.calls[0].error is None and trace.calls[0].result["value"] == 612.0


def test_runaway_loop_is_cut_off_and_marked(nominal):
    def script(body, i):
        return {"role": "assistant", "content": "",
                "tool_calls": [_tc("get_flight_phase")]}

    srv, host, _ = _serve(script)
    try:
        trace = OllamaAgent("v", "m", "sys", host, max_turns=4).run(nominal, 1)
    finally:
        srv.shutdown()
    assert trace.error and "no final answer" in trace.error
    assert not all(r.passed for r in score(nominal, trace))


def test_unreachable_server_is_a_failed_run_not_a_crash(nominal):
    trace = OllamaAgent("v", "m", "sys", "http://127.0.0.1:9", timeout=1).run(nominal, 1)
    assert trace.error and "ollama request failed" in trace.error
