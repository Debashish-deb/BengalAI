#!/usr/bin/env python3
"""Quality dashboard — master plan Page 41."""

from __future__ import annotations

import argparse
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from banglaai_core.paths import get_repo_root
from banglaai_eval.reports import list_eval_reports


def build_dashboard_html(reports: list[dict]) -> str:
    rows = []
    for item in reports:
        run = item.get("run") or {}
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(item.get('suite_id') or ''))}</td>"
            f"<td>{html.escape(str(item.get('status') or ''))}</td>"
            f"<td>{(item.get('pass_rate') or 0) * 100:.1f}%</td>"
            f"<td>{item.get('passed_count')}/{item.get('task_count')}</td>"
            f"<td>{item.get('needs_human_review_count', 0)}</td>"
            f"<td>{html.escape(str(item.get('generated_at') or ''))}</td>"
            f"<td>{html.escape(str(run.get('git_commit') or 'n/a'))}</td>"
            f"<td><code>{html.escape(str(item.get('filename') or ''))}</code></td>"
            "</tr>"
        )

    table_body = "\n".join(rows) if rows else (
        '<tr><td colspan="8">No eval reports found in eval/reports/</td></tr>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>BanglaAI Eval Dashboard</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #0f1419; color: #e8eef5; }}
    h1 {{ margin-bottom: 0.25rem; }}
    p {{ color: #9fb0c3; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 1rem; }}
    th, td {{ border: 1px solid #2a3648; padding: 0.5rem 0.65rem; text-align: left; }}
    th {{ background: #1a2332; }}
    tr:nth-child(even) {{ background: #141c28; }}
    code {{ font-size: 0.85rem; }}
    .links a {{ color: #3d9cf0; margin-right: 1rem; }}
  </style>
</head>
<body>
  <h1>BanglaAI Eval Dashboard</h1>
  <p>Recent suite reports from <code>eval/reports/</code> with run metadata from <code>runs/</code>.</p>
  <div class="links">
    <a href="/review/index.html">Human review UI</a>
    <a href="/v1/eval/reports">JSON API</a>
  </div>
  <table>
    <thead>
      <tr>
        <th>Suite</th>
        <th>Status</th>
        <th>Pass rate</th>
        <th>Tasks</th>
        <th>Human review</th>
        <th>Generated</th>
        <th>Git</th>
        <th>Report file</th>
      </tr>
    </thead>
    <tbody>
      {table_body}
    </tbody>
  </table>
</body>
</html>"""


def load_reports_json(limit: int = 50) -> str:
    payload = {
        "report_count": 0,
        "reports": list_eval_reports(limit=limit),
    }
    payload["report_count"] = len(payload["reports"])
    return json.dumps(payload, indent=2, ensure_ascii=False)


class DashboardHandler(BaseHTTPRequestHandler):
    root: Path = get_repo_root()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/dashboard"}:
            reports = list_eval_reports(limit=50)
            body = build_dashboard_html(reports).encode("utf-8")
            self._send(200, body, "text/html; charset=utf-8")
            return

        if parsed.path == "/api/reports":
            body = load_reports_json().encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")
            return

        if parsed.path.startswith("/review/"):
            rel = parsed.path.lstrip("/")
            file_path = self.root / "frontend" / rel
            if file_path.is_file():
                content_type = "text/html" if file_path.suffix == ".html" else "application/octet-stream"
                if file_path.suffix == ".css":
                    content_type = "text/css"
                elif file_path.suffix == ".js":
                    content_type = "application/javascript"
                self._send(200, file_path.read_bytes(), content_type)
                return

        self._send(404, b"Not found", "text/plain")

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="BanglaAI eval quality dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--json", action="store_true", help="Print reports JSON and exit")
    args = parser.parse_args()

    if args.json:
        print(load_reports_json())
        return

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"Dashboard: http://{args.host}:{args.port}/")
    print(f"Human review: http://{args.host}:{args.port}/review/index.html")
    server.serve_forever()


if __name__ == "__main__":
    main()
