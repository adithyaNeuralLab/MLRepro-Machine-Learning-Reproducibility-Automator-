"""Lightweight standard-library REST API and Web Dashboard for MLRepro."""

from __future__ import annotations

import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from .reports import compare_experiments, render_html_report
from .reproduce import RerunEngine
from .scoring import check_reproducibility_alerts, compute_reproducibility_score


def _load_runs(runs_dir: Path) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    if not runs_dir.exists():
        return runs
    for mf in sorted(runs_dir.glob("*/manifest.json"), reverse=True):
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
            score = compute_reproducibility_score(data)
            data["_run_dir"] = str(mf.parent)
            data["_folder"] = mf.parent.name
            data["_repro_score"] = score["score"]
            data["_repro_grade"] = score["grade"]
            runs.append(data)
        except Exception:
            continue
    return runs


def render_dashboard_html(runs_dir: Path) -> str:
    """Render a centralized interactive HTML dashboard across all experiments."""
    runs = _load_runs(runs_dir)
    rows_json = json.dumps(
        [
            {
                "id": r.get("experiment_id"),
                "folder": r.get("_folder"),
                "name": r.get("name"),
                "status": r.get("status"),
                "score": r.get("_repro_score"),
                "grade": r.get("_repro_grade"),
                "duration": r.get("duration_seconds"),
                "tags": r.get("tags") or [],
                "seed": (r.get("seeds") or {}).get("master_seed"),
                "metrics": {
                    k: v.get("last")
                    for k, v in (r.get("metrics_summary") or {}).items()
                    if isinstance(v, dict)
                },
                "cpu_max": (r.get("hardware") or {}).get("cpu_percent_max"),
                "ram_max": (r.get("hardware") or {}).get("ram_used_gb_max"),
            }
            for r in runs
        ]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MLRepro Experiment Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 24px; background: #0f172a; color: #e2e8f0; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px 0; }}
  .sub {{ color: #94a3b8; margin-bottom: 18px; }}
  .controls {{ display: flex; gap: 10px; margin-bottom: 16px; flex-wrap: wrap; }}
  input, select, button {{ padding: 8px 12px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #e2e8f0; }}
  button {{ background: #2563eb; border-color: #2563eb; cursor: pointer; font-weight: 600; }}
  .card {{ background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 16px; margin-bottom: 16px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid #1f2937; }}
  th {{ color: #94a3b8; }}
  a {{ color: #60a5fa; text-decoration: none; }}
  .pill {{ padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; background: #1e293b; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>MLRepro Centralized Dashboard</h1>
  <div class="sub">Runs directory: <code>{html.escape(str(runs_dir))}</code> &middot; Total runs: {len(runs)}</div>
  <div class="controls">
    <input id="q" placeholder="Filter by name, tag, or ID..." oninput="renderTable()" />
    <select id="status" onchange="renderTable()">
      <option value="">All statuses</option>
      <option value="completed">completed</option>
      <option value="failed">failed</option>
    </select>
  </div>
  <div class="card">
    <table>
      <thead><tr><th>Experiment</th><th>Status</th><th>Score</th><th>Seed</th><th>Duration (s)</th><th>Metrics</th><th>Hardware Peak</th><th>Actions</th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
</div>
<script>
const RUNS = {rows_json};
function renderTable() {{
  const q = document.getElementById('q').value.toLowerCase();
  const st = document.getElementById('status').value;
  const tbody = document.getElementById('tbody');
  const filtered = RUNS.filter(r => {{
    if (st && r.status !== st) return false;
    if (!q) return true;
    return JSON.stringify(r).toLowerCase().includes(q);
  }});
  tbody.innerHTML = filtered.map(r => {{
    const metrics = Object.entries(r.metrics || {{}}).slice(0, 3).map(([k,v]) => k + '=' + Number(v).toFixed(4)).join(', ');
    const hw = 'CPU ' + (r.cpu_max ?? '-') + '% / RAM ' + (r.ram_max ?? '-') + 'GB';
    return '<tr>' +
      '<td><strong>' + r.name + '</strong><br><small>' + r.id + '</small></td>' +
      '<td><span class="pill">' + r.status + '</span></td>' +
      '<td>' + r.score + ' (' + r.grade + ')</td>' +
      '<td>' + (r.seed ?? '-') + '</td>' +
      '<td>' + (r.duration ?? '-') + '</td>' +
      '<td><code>' + (metrics || '-') + '</code></td>' +
      '<td>' + hw + '</td>' +
      '<td><a href="/runs/' + encodeURIComponent(r.folder) + '/report">Report</a> &middot; <a href="/api/runs/' + encodeURIComponent(r.folder) + '">JSON</a></td>' +
    '</tr>';
  }}).join('');
}}
renderTable();
</script>
</body>
</html>
"""


def make_handler(runs_dir: Path) -> type[BaseHTTPRequestHandler]:
    """Create an HTTP request handler bound to ``runs_dir``."""
    root = runs_dir.resolve()

    class MLReproRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, code: int, content: str) -> None:
            body = content.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/dashboard":
                self._send_html(200, render_dashboard_html(root))
                return

            if path == "/api/health":
                self._send_json(200, {"status": "ok", "runs_dir": str(root)})
                return

            if path == "/api/runs":
                self._send_json(200, {"runs": _load_runs(root)})
                return

            if path == "/api/compare":
                qs = parse_qs(parsed.query)
                a = qs.get("a", [""])[0]
                b = qs.get("b", [""])[0]
                if not a or not b:
                    self._send_json(400, {"error": "Provide ?a=<folder>&b=<folder>"})
                    return
                pa = (root / a).resolve()
                pb = (root / b).resolve()
                if not (pa / "manifest.json").is_file() or not (pb / "manifest.json").is_file():
                    self._send_json(404, {"error": "One or both runs not found"})
                    return
                self._send_json(200, compare_experiments(pa, pb))
                return

            if path.startswith("/api/runs/"):
                parts = [p for p in path[len("/api/runs/"):].split("/") if p]
                if not parts:
                    self._send_json(400, {"error": "Missing run ID"})
                    return
                run_folder = (root / parts[0]).resolve()
                if not str(run_folder).startswith(str(root)) or not (run_folder / "manifest.json").is_file():
                    self._send_json(404, {"error": "Run not found"})
                    return
                if len(parts) == 1:
                    data = json.loads((run_folder / "manifest.json").read_text(encoding="utf-8"))
                    data["reproducibility_score"] = compute_reproducibility_score(data)
                    data["alerts"] = check_reproducibility_alerts(data)
                    self._send_json(200, data)
                    return
                if len(parts) >= 3 and parts[1] == "artifacts":
                    art_rel = "/".join(parts[2:])
                    art_file = (run_folder / "artifacts" / art_rel).resolve()
                    if not str(art_file).startswith(str(run_folder)) or not art_file.is_file():
                        self._send_json(404, {"error": "Artifact not found"})
                        return
                    data = art_file.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            if path.startswith("/runs/") and path.endswith("/report"):
                folder = path[len("/runs/"):-len("/report")].strip("/")
                run_folder = (root / folder).resolve()
                if not (run_folder / "manifest.json").is_file():
                    self._send_html(404, "<h1>Run not found</h1>")
                    return
                self._send_html(200, render_html_report(run_folder))
                return

            self._send_json(404, {"error": "Endpoint not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path.startswith("/api/runs/") and parsed.path.endswith("/rerun"):
                folder = parsed.path[len("/api/runs/"):-len("/rerun")].strip("/")
                run_folder = (root / folder).resolve()
                if not (run_folder / "manifest.json").is_file():
                    self._send_json(404, {"error": "Run not found"})
                    return
                try:
                    res = RerunEngine().rerun_command(run_folder, output_dir=root)
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return
            self._send_json(404, {"error": "Endpoint not found"})

    return MLReproRequestHandler


def create_server(
    runs_dir: Path | str = "mlrepro_runs",
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer serving the MLRepro REST API and dashboard."""
    handler = make_handler(Path(runs_dir))
    return ThreadingHTTPServer((host, port), handler)


def serve_dashboard(
    runs_dir: Path | str = "mlrepro_runs",
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:  # pragma: no cover
    """Start the MLRepro web dashboard server until interrupted."""
    server = create_server(runs_dir=runs_dir, host=host, port=port)
    print(f"MLRepro dashboard listening on http://{host}:{port}")
    try:
        server.serve_forever()
    finally:
        server.server_close()
