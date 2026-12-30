"""Web dashboard with photo upload. Run: python dashboard.py, then open http://localhost:8000"""
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

import alerts
import config
import storage
from detector import Detector, draw

# Uses your trained model when ROBOFLOW_API_KEY is set, otherwise the basic dark-spot mode.
detector = Detector("roboflow" if os.getenv("ROBOFLOW_API_KEY") else None)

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
.btn{display:inline-block;margin-right:12px;padding:12px 22px;border-radius:10px;border:0;
background:linear-gradient(135deg,#2aa45c,#17693a);color:#fff;font-weight:600;cursor:pointer;
box-shadow:0 4px 12px #1f8a4c55;transition:transform .15s,filter .15s}
.btn:hover{transform:translateY(-2px);filter:brightness(1.1)}.btn:active{transform:scale(.96)}
.btn:focus-within{outline:3px solid #7ddba3}
.file{position:absolute;opacity:0;width:1px;height:1px}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:7px;border-bottom:1px solid #8883}
"""

UPLOAD = """<div class='card'><h2>Check a photo</h2>
<label class='btn'>&#128247; Upload grain photo<input class='file' type='file' id='file' accept='image/jpeg,image/png'></label> <small id='msg'>Choose a JPG or PNG</small></div>"""

SCRIPT = """<script>
const input = document.getElementById('file'), msg = document.getElementById('msg');
let busy = false;
function clickSound() {
  const audio = new AudioContext(), tone = audio.createOscillator(), volume = audio.createGain();
  tone.frequency.value = 880;
  volume.gain.setValueAtTime(0.2, audio.currentTime);
  volume.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 0.15);
  tone.connect(volume).connect(audio.destination);
  tone.start();
  tone.stop(audio.currentTime + 0.15);
  tone.onended = () => audio.close();
}
input.onclick = () => { busy = true; clickSound(); };
input.oncancel = () => busy = false;
input.onchange = async () => {
  if (!input.files.length) return;
  busy = true;
  msg.textContent = 'Checking...';
  try {
    const reply = await fetch('/upload', {method: 'POST', headers: {'X-Upload': '1'}, body: input.files[0]});
    if (reply.ok) location.reload();
    else msg.textContent = 'Could not check that picture. Look at the terminal.';
  } catch (error) {
    msg.textContent = 'Upload failed. Is the dashboard still running?';
  }
  busy = false;
};
setInterval(() => { if (!busy) location.reload(); }, 10000);
</script>"""


def check_photo(data):
    """Counts insects in an uploaded picture. Returns False if it is not a picture."""
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return False
    height, width = frame.shape[:2]
    if width > 640 and not detector.key:
        frame = cv2.resize(frame, (640, height * 640 // width))
    boxes = detector.detect(frame)
    count = len(boxes)
    rows = storage.history(1)
    previous = int(rows[-1]["count"]) if rows else None
    cv2.imwrite(config.PHOTO_FILE, draw(frame, boxes))
    storage.save(count)
    if alerts.should_alert(count, previous):
        alerts.send(f"Pest warning: {count} insects detected. Check the grain.")
    return True


def card(title, value):
    return f"<div class='card'><small>{title}</small><div class='big'>{value}</div></div>"


def colour(count):
    return "var(--bad)" if count >= config.THRESHOLD else "var(--ok)"


def page():
    rows = storage.history()
    if not rows:
        body = "<div class='card'>No readings yet. Upload a photo.</div>"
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
            f"<th>Status</th></tr>{table}</table></div>")
    return ("<!doctype html><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Grain Pest Monitor</title><style>{STYLE}</style>"
            "<main><h1>Grain Pest Monitor</h1><small>Stored rice and wheat</small>"
            f"{UPLOAD}{body}</main>{SCRIPT}")


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/latest.jpg" and os.path.exists(config.PHOTO_FILE):
            with open(config.PHOTO_FILE, "rb") as f:
                self.reply(f.read(), "image/jpeg")
        elif path == "/":
            self.reply(page().encode(), "text/html; charset=utf-8")
        else:
            self.send_error(404)

    def do_POST(self):
        size = int(self.headers.get("Content-Length", 0))
        if self.path != "/upload" or self.headers.get("X-Upload") != "1" or not 0 < size <= 15_000_000:
            return self.send_error(400)
        try:
            checked = check_photo(self.rfile.read(size))
        except RuntimeError as error:
            print(error)
            return self.send_error(502)
        if checked:
            self.reply(b"ok", "text/plain")
        else:
            self.send_error(400)


if __name__ == "__main__":
    print("Mode:", "trained model" if detector.key else "basic (dark spots)")
    print(f"Dashboard running at http://localhost:{config.PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("0.0.0.0", config.PORT), Handler).serve_forever()
