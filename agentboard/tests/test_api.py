import json
from pathlib import Path

import pytest

from app import create_app


@pytest.fixture
def client(tmp_path):
    def r(sid, details=None):
        return json.dumps({"scenario_id": sid, "details": details or {},
                           "trace": {"calls": [{"name": "t", "args": {}, "result": 1, "error": None}],
                                     "raw_final": "x", "error": None}})
    (tmp_path / "one.jsonl").write_text("\n".join([r("a"), r("a", {"c": "m"}), r("b")]) + "\n")
    (tmp_path / "two.jsonl").write_text("\n".join([r("a"), r("b")]) + "\n")
    return create_app(tmp_path).test_client()


def test_lists_runs(client):
    names = [x["name"] for x in client.get("/api/runs").get_json()["runs"]]
    assert names == ["one", "two"]


def test_summary_and_trials(client):
    s = client.get("/api/run/one").get_json()
    assert s["trials"] == 3 and s["pass"] == 2 and s["fail"] == 1
    t = client.get("/api/run/one/trials?scenario=a&status=fail").get_json()
    assert [x["index"] for x in t] == [1]


def test_trial_detail_and_bounds(client):
    d = client.get("/api/run/one/trial/1").get_json()
    assert d["status"] == "fail" and d["details"] == {"c": "m"}
    assert client.get("/api/run/one/trial/99").status_code == 404


def test_unknown_run_is_404_json(client):
    r = client.get("/api/run/missing")
    assert r.status_code == 404 and "error" in r.get_json()


@pytest.mark.parametrize("name", ["..%2Fsecret", "..", "one.jsonl", "one/../one"])
def test_names_cannot_escape_runs_folder(client, name):
    assert client.get(f"/api/run/{name}").status_code == 404


def test_compare(client):
    out = client.get("/api/compare?a=one&b=two").get_json()
    assert {s["scenario_id"] for s in out["scenarios"]} == {"a", "b"}
    assert client.get("/api/compare?a=one").status_code == 404


def test_missing_folder_gives_empty_list(tmp_path):
    c = create_app(tmp_path / "nope").test_client()
    assert c.get("/api/runs").get_json()["runs"] == []


def test_index_served():
    c = create_app(Path(".")).test_client()
    assert c.get("/").status_code == 200
