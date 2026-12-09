"""agentboard server.  python app.py --runs path/to/runs"""
from __future__ import annotations

import argparse
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory

from agentboard import loader

STATIC = Path(__file__).parent / "agentboard" / "static"


def create_app(runs_dir: str | Path) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.json.sort_keys = False  # keep tool-call keys in the order the tool returned them
    runs_dir = Path(runs_dir)
    cache: dict[str, tuple[float, list, int]] = {}

    def files() -> dict[str, Path]:
        return {p.stem: p for p in sorted(runs_dir.glob("*.jsonl"))} if runs_dir.is_dir() else {}

    def rows_for(name: str):
        """Look up by listed name only, so no user input ever becomes a path."""
        path = files().get(name)
        if path is None:
            abort(404, description=f"No run named '{name}'.")
        mtime = path.stat().st_mtime
        hit = cache.get(name)
        if hit is None or hit[0] != mtime:
            rows, skipped = loader.load_run(path)
            cache[name] = (mtime, rows, skipped)
        return cache[name][1], cache[name][2]

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    @app.get("/static/<path:fname>")
    def static_files(fname):
        return send_from_directory(STATIC, fname)

    @app.get("/api/runs")
    def runs():
        out = []
        for name in files():
            rows, skipped = rows_for(name)
            out.append({"name": name, "trials": len(rows), "skipped_lines": skipped})
        return jsonify({"folder": str(runs_dir), "runs": out})

    @app.get("/api/run/<name>")
    def run_summary(name):
        rows, skipped = rows_for(name)
        return jsonify(loader.summarise(rows, skipped))

    @app.get("/api/run/<name>/trials")
    def run_trials(name):
        rows, _ = rows_for(name)
        return jsonify(loader.trial_list(rows, request.args.get("scenario"),
                                         request.args.get("status")))

    @app.get("/api/run/<name>/trial/<int:index>")
    def run_trial(name, index):
        rows, _ = rows_for(name)
        if not 0 <= index < len(rows):
            abort(404, description="No such trial.")
        row = rows[index]
        return jsonify({"index": index, "status": loader.trial_status(row), **row})

    @app.get("/api/compare")
    def run_compare():
        a, _ = rows_for(request.args.get("a", ""))
        b, _ = rows_for(request.args.get("b", ""))
        return jsonify(loader.compare(a, b))

    @app.errorhandler(404)
    def not_found(err):
        return jsonify({"error": getattr(err, "description", "Not found")}), 404

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="folder containing *.jsonl run files")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    print(f"Serving {Path(args.runs).resolve()} at http://127.0.0.1:{args.port}")
    create_app(args.runs).run(host="127.0.0.1", port=args.port)
