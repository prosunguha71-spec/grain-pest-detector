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
[hidden]{display:none!important}.btn{display:inline-block;margin-right:12px;padding:12px 22px;border-radius:10px;border:0;
background:linear-gradient(135deg,#2aa45c,#17693a);color:#fff;font-weight:600;cursor:pointer;
box-shadow:0 4px 12px #1f8a4c55;transition:transform .15s,filter .15s}
.btn:hover{transform:translateY(-2px);filter:brightness(1.1)}.btn:active{transform:scale(.96)}
.btn:focus-within{outline:3px solid #7ddba3}
.file{position:absolute;opacity:0;width:1px;height:1px}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:7px;border-bottom:1px solid #8883}
a.btn{text-decoration:none}html{scroll-behavior:smooth;scroll-padding-top:60px}
nav{position:sticky;top:0;z-index:5;display:flex;justify-content:center;gap:6px;flex-wrap:wrap;padding:10px;background:var(--card);box-shadow:0 2px 8px #0003}
nav a{color:var(--text);text-decoration:none;font-weight:600;padding:7px 16px;border-radius:8px}
nav a{border:1px solid #8884;transition:transform .15s,background .25s,color .25s;position:relative}
nav a:hover,nav a:focus-visible{transform:translateY(-2px);border-color:#2aa45c}
nav a.on{background:linear-gradient(135deg,#2aa45c,#17693a);border-color:transparent;color:#fff}
nav a.on::after{content:'';position:absolute;left:18%;right:18%;bottom:-8px;height:3px;border-radius:3px;background:#2aa45c;animation:line .35s ease-out}
@keyframes line{from{transform:scaleX(0)}}
.printonly{display:none}
@media print{:root{color-scheme:light;--bg:#fff;--card:#fff;--text:#17211b;--muted:#555}
*{animation:none!important;transition:none!important;-webkit-print-color-adjust:exact;print-color-adjust:exact}
nav,#intro,#scan,#video,.btn,main .card:has(#start),main .card:has(#temp),main .card:has(#test),main .card:has(#call),main .card:has([href='/history.csv']){display:none!important}
.printonly{display:block}.card{break-inside:avoid;box-shadow:none;border:1px solid #ccc}img{max-height:320px}}
.scanning{position:relative;overflow:hidden}
.scanning::after{content:'';position:absolute;left:0;right:0;top:0;height:3px;background:#5ee08f;box-shadow:0 0 16px 4px #5ee08f;animation:sweep .7s ease-in-out 2 alternate forwards;opacity:.9}
@keyframes sweep{to{top:calc(100% - 3px)}}
.danger{animation:pulse 1.2s infinite}@keyframes pulse{50%{box-shadow:0 0 0 8px #c83a3266;filter:brightness(1.15)}}
.fresh .card{animation:rise .5s ease-out backwards}@keyframes rise{from{opacity:0;transform:translateY(16px)}}
.graphs{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:0 16px}
.play .chart div{transform-origin:bottom;animation:grow .8s ease-out backwards}@keyframes grow{from{transform:scaleY(0)}}
.play polyline{stroke-dasharray:1;animation:draw 1.5s ease-out backwards}
.play circle{animation:dot .4s 1.3s backwards}@keyframes dot{from{opacity:0}}@keyframes draw{from{stroke-dashoffset:1}}
@media(prefers-reduced-motion:reduce){.danger,.fresh .card,.play .chart div,.play polyline,.play circle{animation:none}html{scroll-behavior:auto}}input[type=tel]{width:200px;padding:8px;margin:0 12px 8px 6px;border-radius:8px;border:1px solid #8886;background:var(--card);color:var(--text)}
input[type=number]{width:90px;padding:8px;margin:0 12px 8px 6px;border-radius:8px;border:1px solid #8886;background:var(--card);color:var(--text)}
"""

UPLOAD = """<div class='card' id='scan'><h2>Check a photo</h2>
<label class='btn'>&#128247; Upload grain photo<input class='file' type='file' id='file' accept='image/jpeg,image/png'></label> <small id='msg'>Choose a JPG or PNG</small></div>
<div class='card'><h2>Live camera</h2>
<button class='btn' id='start'>Start camera</button><button class='btn' id='snap' hidden>Check this view</button><button class='btn' id='stop' hidden>Stop camera</button>
<label> Camera <select id='pick' style='padding:8px;border-radius:8px'><option value=''>Default</option></select></label> <small id='cam'></small><video id='video' autoplay playsinline muted hidden style='width:100%;max-width:640px;display:block;margin-top:12px;border-radius:8px'></video></div>"""

SCRIPT = """<script>
const input = document.getElementById('file'), msg = document.getElementById('msg');
const temp = document.getElementById('temp'), hum = document.getElementById('hum');
function climate() {
  const t = parseFloat(temp.value), h = parseFloat(hum.value), out = document.getElementById('climate');
  if (isNaN(t) || isNaN(h) || h < 0 || h > 100) { out.textContent = 'Enter temperature and humidity (0 to 100).'; out.style.color = ''; return; }
  let text = 'Low risk: conditions are less favourable for insects.', colour = 'var(--ok)';
  if (t >= 25 && t <= 35 && h >= 65) { text = 'High risk: warm and humid. Check the grain often and dry it.'; colour = 'var(--bad)'; }
  else if (t >= 15 && t <= 35 && h >= 40) { text = 'Medium risk: insects can breed. Keep the grain dry and cool.'; colour = '#c98a12'; }
  out.textContent = text; out.style.color = colour;
}
for (const box of [temp, hum]) {
  try { box.value = localStorage.getItem(box.id) || ''; } catch (error) {}
  box.oninput = () => { try { localStorage.setItem(box.id, box.value); } catch (error) {} climate(); };
}
climate();
const test = document.getElementById('test');
test.onclick = async () => {
  const note = document.getElementById('phone');
  note.textContent = 'Sending...';
  busy = true;
  try {
    const reply = await fetch('/test-alert', {method: 'POST', headers: {'X-Upload': '1'}});
    note.textContent = reply.ok ? 'Test message sent. Check Telegram.' : 'Not sent. Set TG_TOKEN and TG_CHAT_ID, then restart.';
  } catch (error) {
    note.textContent = 'Is the dashboard still running?';
  }
  busy = false;
};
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
// Count up and slide in only when the readings change, not on every refresh.
try {
  const seen = document.querySelector('table')?.textContent || '';
  if (sessionStorage.getItem('seen') !== seen && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
    sessionStorage.setItem('seen', seen);
    const delay = sessionStorage.getItem('counted') ? 0 : 2700;  // wait for the opening animation
    sessionStorage.setItem('counted', '1');
    setTimeout(() => {
      document.querySelector('main').classList.add('fresh');
      for (const el of document.querySelectorAll('.big')) {
        const end = Number(el.textContent);
        if (!Number.isInteger(end)) continue;
        const start = performance.now();
        const step = now => {
          const part = Math.min(Math.max((now - start) / 900, 0), 1);
          el.textContent = Math.round(end * part);
          if (part < 1) requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
      }
    }, delay);
  }
} catch (error) {}
// Draw the graphs each time they scroll into view, but not again on the 10-second refresh.
const graphs = document.querySelector('.graphs');
if (graphs) {
  const data = document.querySelector('table').textContent;
  let first = true;
  new IntersectionObserver(([seen]) => {
    let drawn = false;
    try { drawn = first && sessionStorage.getItem('drawn') === data; } catch (error) {}
    first = false;
    graphs.classList.toggle('play', seen.isIntersecting && !drawn);
    if (seen.isIntersecting) try { sessionStorage.setItem('drawn', data); } catch (error) {}
  }, {threshold: 0.3}).observe(graphs);
}
// Menu buttons: highlight the chosen one and give each section its own motion.
const links = [...document.querySelectorAll('nav a')];
const mark = hash => links.forEach(a => a.classList.toggle('on', a.hash === (hash || '#home')));
mark(location.hash);
const move = (elements, from) => {
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  [...elements].forEach((el, i) => el.animate(
    [{opacity: 0, transform: from}, {opacity: 1, transform: 'none'}],
    {duration: 500, delay: i * 90, easing: 'cubic-bezier(.2,.8,.2,1)', fill: 'backwards'}));
};
for (const link of links) link.addEventListener('click', () => {
  mark(link.hash);
  if (link.hash === '#home') move(document.querySelector('main').children, 'translateY(24px)');
  if (link.hash === '#scan') {
    const box = document.getElementById('scan');
    box.classList.remove('scanning'); void box.offsetWidth; box.classList.add('scanning');
    setTimeout(() => box.classList.remove('scanning'), 1500);
  }
  const area = document.getElementById('history');
  if (link.hash === '#history' && area) {
    area.classList.remove('play'); void area.offsetWidth; area.classList.add('play');
    move(document.querySelectorAll('tr'), 'translateX(-30px)');
  }
  if (link.hash === '#settings') {
    const first = document.getElementById('settings');
    const all = [...first.parentElement.children];
    move(all.slice(all.indexOf(first)), 'translateX(40px)');
  }
});
// The phone number is saved only in this browser, never in the code.
const number = document.getElementById('number');
try { number.value = localStorage.getItem('number') || ''; } catch (error) {}
number.oninput = () => { try { localStorage.setItem('number', number.value); } catch (error) {} };
document.getElementById('call').onclick = () => {
  const digits = number.value.replace(/[^0-9+]/g, ''), note = document.getElementById('callmsg');
  if (digits.replace('+', '').length < 3) { note.textContent = ' Type a phone number first.'; return; }
  note.textContent = ' Opening your calling app...';
  location.href = 'tel:' + digits;
};
// Live camera: the picture is sent to the same check as an uploaded photo.
const video = document.getElementById('video'), note = document.getElementById('cam');
const start = document.getElementById('start'), snap = document.getElementById('snap'), stop = document.getElementById('stop');
let stream = null;
const show = on => { start.hidden = on; snap.hidden = stop.hidden = video.hidden = !on; };
const pick = document.getElementById('pick');
async function listCameras() {
  let saved = '';
  try { saved = localStorage.getItem('camid') || ''; } catch (error) {}
  const cameras = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput' && d.deviceId);
  if (!cameras.length) return;  // names appear after camera access is allowed
  pick.replaceChildren(...cameras.map((d, i) => new Option(d.label || 'Camera ' + (i + 1), d.deviceId)));
  const active = stream?.getVideoTracks()[0].getSettings().deviceId;
  pick.value = active || (cameras.some(d => d.deviceId === saved) ? saved : cameras[0].deviceId);
}
listCameras().catch(() => {});
pick.onchange = () => {
  try { localStorage.setItem('camid', pick.value); } catch (error) {}
  if (stream) { stop.onclick(); start.onclick(); }
};
start.onclick = async () => {
  let id = pick.value;
  try { id = id || localStorage.getItem('camid'); } catch (error) {}
  try {
    let missing = false;
    try {  // "exact" makes the browser open the chosen camera, not its default one
      stream = await navigator.mediaDevices.getUserMedia({video: id ? {deviceId: {exact: id}} : true});
    } catch (error) {
      if (!id) throw error;
      stream = await navigator.mediaDevices.getUserMedia({video: true});
      missing = true;
    }
    video.srcObject = stream;
    note.textContent = missing ? 'Could not open that camera, so another one is showing.' : '';
    show(true);
    await listCameras();
  } catch (error) { note.textContent = 'Camera not available. Allow camera access in the browser.'; }
};
stop.onclick = () => {
  stream?.getTracks().forEach(track => track.stop());
  stream = null;
  show(false);
};
snap.onclick = () => {
  if (!video.videoWidth) return;
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  note.textContent = 'Checking...';
  snap.disabled = true;
  canvas.toBlob(async picture => {
    try {
      const reply = await fetch('/upload', {method: 'POST', headers: {'X-Upload': '1'}, body: picture});
      if (reply.ok) { try { sessionStorage.setItem('camera', '1'); } catch (error) {} location.reload(); return; }
      note.textContent = 'Could not check it. Look at the terminal.';
    } catch (error) { note.textContent = 'Is the dashboard still running?'; }
    snap.disabled = false;
  }, 'image/jpeg', 0.92);
};
try {  // turn the camera back on after the page reloads with a new result
  if (sessionStorage.getItem('camera')) { sessionStorage.removeItem('camera'); start.click(); }
} catch (error) {}
// PDF report: the browser's print window can save this page as a PDF.
let printing = false;
addEventListener('beforeprint', () => {
  printing = true;
  document.getElementById('when').textContent = 'Report made on ' + new Date().toLocaleString();
});
addEventListener('afterprint', () => printing = false);
document.getElementById('pdf').onclick = () => window.print();
// Warning level setting.
const level = document.getElementById('level');
document.getElementById('save').onclick = async () => {
  const note = document.getElementById('saved');
  try {
    const reply = await fetch('/settings', {method: 'POST', headers: {'X-Upload': '1'}, body: level.value});
    if (reply.ok) location.reload();
    else note.textContent = 'Type a whole number from 1 to 1000.';
  } catch (error) { note.textContent = 'Is the dashboard still running?'; }
};
setInterval(() => { if (!busy && !stream && !printing && ![temp, hum, number, level].includes(document.activeElement)) location.reload(); }, 10000);
</script>"""


# Opening animation: shown once per browser tab, click to skip.
INTRO = """<style>
#intro{position:fixed;inset:0;z-index:9;display:flex;flex-direction:column;align-items:center;justify-content:center;
background:#0f2418;color:#f3ead2;cursor:pointer;animation:leave .5s 2.6s forwards}
#intro h1{margin:22px 0 14px;font-size:30px;text-align:center}
.sack{position:relative;width:180px;height:120px;overflow:hidden;border-radius:14px;border:2px solid #f3ead255}
.sack i{position:absolute;width:22px;height:9px;border-radius:50%;background:#e8d9a8}
.sack b{position:absolute;left:104px;top:62px;width:12px;height:17px;border-radius:50%;background:#7a4a24;
animation:found .3s 1.4s forwards}
.sack em{position:absolute;left:0;right:0;top:0;height:3px;background:#5ee08f;box-shadow:0 0 14px #5ee08f;
animation:scan 2s ease-in-out forwards}
.load{width:180px;height:5px;background:#ffffff22;border-radius:3px;overflow:hidden}
.load div{height:100%;background:#5ee08f;transform-origin:left;animation:fill 2.5s ease-out forwards}
@keyframes scan{from{top:0}to{top:117px}}@keyframes fill{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes found{to{box-shadow:0 0 0 3px #ff6b5e}}@keyframes leave{to{opacity:0;visibility:hidden}}
@media(prefers-reduced-motion:reduce){#intro{display:none}}
</style>
<div id='intro'><div class='sack'>
<i style='left:14px;top:18px;rotate:25deg'></i><i style='left:62px;top:12px;rotate:-20deg'></i><i style='left:118px;top:22px;rotate:40deg'></i>
<i style='left:30px;top:52px;rotate:-35deg'></i><i style='left:72px;top:44px;rotate:10deg'></i><i style='left:140px;top:58px;rotate:-15deg'></i>
<i style='left:16px;top:88px;rotate:15deg'></i><i style='left:66px;top:84px;rotate:-40deg'></i><i style='left:132px;top:92px;rotate:30deg'></i>
<b></b><em></em></div><h1>Grain Pest Monitor</h1><div class='load'><div></div></div></div>
<script>
(() => {
  const intro = document.getElementById('intro');
  intro.onclick = () => intro.remove();
  try {
    if (sessionStorage.getItem('intro')) intro.remove();
    sessionStorage.setItem('intro', '1');
  } catch (error) {}
})();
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


def risk(count):
    """Returns (level, advice, colour) for the latest count."""
    if count >= config.THRESHOLD:
        return "Danger", "Inspect the sack now and separate the affected grain.", "var(--bad)"
    if count > 0:
        return "Watch", "A few insects seen. Check again soon and keep the grain dry.", "#c98a12"
    return "Safe", "No insects seen in the latest photo. Keep checking regularly.", "var(--ok)"


def change(counts):
    if len(counts) < 2:
        return "-"
    difference = counts[-1] - counts[-2]
    if difference == 0:
        return "No change"
    return f"&#9650; {difference} more" if difference > 0 else f"&#9660; {-difference} fewer"


def trend(rows, counts):
    """Line graph of recent counts, with the warning level as a dashed line."""
    top = max(counts + [config.THRESHOLD])
    x = lambda i: 40 + i * 540 / max(len(counts) - 1, 1)
    y = lambda c: 170 - c * 150 / top
    line = " ".join(f"{x(i):.0f},{y(c):.0f}" for i, c in enumerate(counts))
    dots = "".join(
        f"<circle cx='{x(i):.0f}' cy='{y(c):.0f}' r='5' style='fill:{colour(c)}'>"
        f"<title>{r['time'].replace('T', ' ')}: {c}</title></circle>"
        for i, (r, c) in enumerate(zip(rows, counts)))
    if len(counts) < 2:
        word = "Upload one more photo to see a trend."
    elif counts[-1] > counts[-2]:
        word = "Up since the last photo."
    elif counts[-1] < counts[-2]:
        word = "Down since the last photo."
    else:
        word = "Same as the last photo."
    limit = y(config.THRESHOLD)
    return (
        "<svg viewBox='0 0 600 190' width='100%' role='img' aria-label='Insect count trend' "
        "style='fill:currentColor;font-size:12px'>"
        f"<line x1='40' x2='580' y1='170' y2='170' stroke='#8886'/><text x='8' y='174'>0</text>"
        f"<text x='8' y='24'>{top}</text>"
        f"<line x1='40' x2='580' y1='{limit:.0f}' y2='{limit:.0f}' stroke='#c83a32' stroke-dasharray='6 5'/>"
        f"<polyline pathLength='1' points='{line}' fill='none' stroke='#2aa45c' stroke-width='3'/>{dots}</svg>"
        f"<small>{word} Red dashed line: warning level ({config.THRESHOLD}). Oldest on the left.</small>")


def bars(rows, counts):
    top = max(counts + [1])
    columns = "".join(
        f"<div title='{r['time'].replace('T', ' ')}: {c}' style='height:{c * 100 // top}%;background:{colour(c)}'></div>"
        for r, c in zip(rows, counts))
    return (f"<div class='chart'>{columns}</div>"
            "<small>One bar for each photo. Red means warning. Oldest on the left.</small>")


SETTINGS_FILE = "settings.txt"  # remembers the warning level after a restart


def set_level(text):
    """Changes the warning level. Returns False unless it is a whole number from 1 to 1000."""
    if not (text.isascii() and text.isdigit() and 1 <= int(text) <= 1000):
        return False
    config.THRESHOLD = int(text)
    return True


if os.path.exists(SETTINGS_FILE):
    with open(SETTINGS_FILE) as saved:
        set_level(saved.read().strip())


def tools():
    ready = bool(os.getenv("TG_TOKEN") and os.getenv("TG_CHAT_ID"))
    state = "Set up" if ready else "Not set up yet"
    return (
        "<div class='card' id='settings'><h2>Warning level</h2>"
        f"<label>Warn at this many insects <input type='number' id='level' min='1' max='1000' value='{config.THRESHOLD}'></label>"
        "<button class='btn' id='save'>Save</button><small id='saved'></small></div>"
        "<div class='card'><h2>Storage conditions</h2>"
        "<label>Temperature &deg;C<input type='number' id='temp' step='0.1'></label>"
        "<label>Humidity %<input type='number' id='hum' min='0' max='100'></label>"
        "<div id='climate'></div><small>A simple guide, not a measurement of insects.</small></div>"
        "<div class='card'><h2>Phone alerts</h2>"
        "<button class='btn' id='test'>Send test alert</button>"
        f"<small id='phone'>{state}</small></div>"
        "<div class='card'><h2>Call for help</h2>"
        "<label>Phone number <input type='tel' id='number' placeholder='Owner or pest control'></label> "
        "<a class='btn' id='call'>&#128222; Call</a><small id='callmsg'></small></div>"
        "<div class='card'><h2>History</h2>"
        "<a class='btn' href='/history.csv' download>Download history</a>"
        "<small>Opens in Excel</small></div>")


def page():
    rows = storage.history()
    if not rows:
        body = "<div class='card'>No readings yet. Upload a photo.</div>"
    else:
        counts = [int(r["count"]) for r in rows]
        now = counts[-1]
        level, advice, shade = risk(now)
        table = "".join(
            f"<tr><td>{r['time'].replace('T', ' ')}</td><td>{c}</td>"
            f"<td style='color:{colour(c)}'>{'Warning' if c >= config.THRESHOLD else 'Normal'}</td></tr>"
            for r, c in list(zip(rows, counts))[::-1][:8])
        body = (
            f"<div class='status{' danger' if level == 'Danger' else ''}' style='background:{shade}'>{level}: {advice}</div>"
            f"<div class='grid'>"
            + card("Latest count", now) + card("Since last photo", change(counts))
            + card("Highest (recent)", max(counts))
            + card("Average (recent)", f"{sum(counts) / len(counts):.1f}")
            + card("Warning level", config.THRESHOLD)
            + "</div><div class='card'><h2>Latest photo</h2><img src='/latest.jpg' alt='Latest sample'></div>"
            "<div class='graphs' id='history'>"
            f"<div class='card'><h2>Counts per photo (bar graph)</h2>{bars(rows, counts)}</div>"
            f"<div class='card'><h2>Count trend (line graph)</h2>{trend(rows, counts)}</div></div>"
            "<div class='card'><h2>Recent readings</h2><table><tr><th>Time</th><th>Count</th>"
            f"<th>Status</th></tr>{table}</table></div>")
    return ("<!doctype html><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Grain Pest Monitor</title><style>{STYLE}</style>{INTRO}"
            "<nav><a href='#home'><span>&#127968;</span> Home</a><a href='#scan'><span>&#128247;</span> Scan</a><a href='#history'><span>&#128200;</span> History</a><a href='#settings'><span>&#9881;&#65039;</span> Settings</a></nav>"
            "<main><h1 id='home'>Grain Pest Monitor</h1><small>Stored rice and wheat</small>"
            "<div><button class='btn' id='pdf' style='margin-top:12px'>&#128196; Save PDF report</button></div><small class='printonly' id='when'></small>"
            ""
            f"{UPLOAD}{body}{tools()}</main>{SCRIPT}")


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
        elif path == "/history.csv" and os.path.exists(config.CSV_FILE):
            with open(config.CSV_FILE, "rb") as f:
                self.reply(f.read(), "text/csv")
        elif path == "/":
            self.reply(page().encode(), "text/html; charset=utf-8")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/test-alert" and self.headers.get("X-Upload") == "1":
            if alerts.send("Test alert from your grain pest detector."):
                return self.reply(b"ok", "text/plain")
            return self.send_error(503)
        size = int(self.headers.get("Content-Length", 0))
        if self.path == "/settings" and self.headers.get("X-Upload") == "1" and 0 < size <= 10:
            text = self.rfile.read(size).decode(errors="ignore")
            if not set_level(text):
                return self.send_error(400)
            with open(SETTINGS_FILE, "w") as f:
                f.write(text)
            return self.reply(b"ok", "text/plain")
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
