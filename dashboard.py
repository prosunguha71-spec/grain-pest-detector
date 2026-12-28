"""Web dashboard. Run: python dashboard.py, then open http://localhost:8000"""
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import config
import storage

STYLE = """
:root{color-scheme:light dark;--bg:#f4f6f4;--card:#fff;--text:#17211b;--muted:#66736b;--ok:#1f8a4c;--bad:#c83a32}
@media(prefers-color-scheme:dark){:root{--bg:#111512;--card:#1b211d;--text:#eef3ef;--muted:#9aa89f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:Segoe UI,sans-serif}
main{max-width:960px;margin:auto;padding:20px}h1{margin:0}h2{font-size:16px;margin:0 0 12px}small{color:var(--muted)}
.card{background:var(--card);border-radius:12px;padding:16px;margin-top:16px;box-shadow:0 1px 4px #0002}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:0 16px}
.big{font-size:32px;font-weight:700}.status{color:#fff;padding:14px 16px;border-radius:12px;margin-top:16px;font-weight:600}
img{max-width:100%;border-radius:8px}.chart{display:flex;align-items:flex-end;gap:4px;height:140px}
.chart div{flex:1;max-width:32px;min-height:2px;border-radius:3px 3px 0 0}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:7px;border-bottom:1px solid #8883}
"""


def card(title, value):
    return f"<div class='card'><small>{title}</small><div class='big'>{value}</div></div>"


def colour(count):
    return "var(--bad)" if count >= config.THRESHOLD else "var(--ok)"


def page():
    rows = storage.history()
    if not rows:
        body = "<div class='card'>No readings yet. Run main.py first.</div>"
    else:
        counts = [int(r["count"]) for r in rows]
        now, top = counts[-1], max(counts + [1])
        status = ("Warning: inspect the grain" if now >= config.THRESHOLD
                  else "Below the warning level")
        bars = "".join(
            f"<div title='{r['time'].replace('T', ' ')}: {c}' "
            f"style='height:{c * 100 // top}%;background:{colour(c)}'></div>"
            for r, c in zip(rows, counts))
        table = "".join(
            f"<tr><td>{r['time'].replace('T', ' ')}</td><td>{c}</td>"
            f"<td style='color:{colour(c)}'>{'Warning' if c >= config.THRESHOLD else 'Normal'}</td></tr>"
            for r, c in list(zip(rows, counts))[::-1][:8])
        body = (
            f"<div class='status' style='background:{colour(now)}'>{status}</div><div class='grid'>"
            + card("Latest count", now) + card("Highest (recent)", max(counts))
            + card("Average (recent)", f"{sum(counts) / len(counts):.1f}")
            + card("Warning level", config.THRESHOLD)
            + "</div><div class='card'><h2>Latest photo</h2><img src='/latest.jpg' alt='Latest sample'></div>"
            f"<div class='card'><h2>Count trend</h2><div class='chart'>{bars}</div></div>"
            "<div class='card'><h2>Recent readings</h2><table><tr><th>Time</th><th>Count</th>"
            f"<th>Status</th></tr>{table}</table></div>"
            f"<p><small>Last check: {rows[-1]['time'].replace('T', ' ')}</small></p>")
    return ("<!doctype html><meta charset='utf-8'><meta http-equiv='refresh' content='10'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Grain Pest Monitor</title><style>{STYLE}</style>"
            f"<main><h1>Grain Pest Monitor</h1><small>Stored rice and wheat · refreshes every 10 s</small>{body}</main>")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/latest.jpg" and os.path.exists(config.PHOTO_FILE):
            with open(config.PHOTO_FILE, "rb") as f:
                body, kind = f.read(), "image/jpeg"
        elif self.path == "/":
            body, kind = page().encode(), "text/html; charset=utf-8"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    print(f"Dashboard running at http://localhost:{config.PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("0.0.0.0", config.PORT), Handler).serve_forever()
