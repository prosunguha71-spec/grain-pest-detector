"""Web dashboard with photo upload. Run: python dashboard.py, then open http://localhost:8000"""
import base64
import hmac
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
async function send(file) {
  if (!file || !['image/jpeg', 'image/png'].includes(file.type)) { msg.textContent = 'Please choose a JPG or PNG picture.'; return; }
  busy = true;
  const card = document.getElementById('scan'), preview = new Image(), bar = document.createElement('div');
  preview.id = 'preview'; preview.alt = 'Selected picture'; preview.src = URL.createObjectURL(file);
  bar.className = 'working';
  card.querySelectorAll('#preview, .working').forEach(el => el.remove());
  card.append(preview, bar);
  msg.textContent = 'Checking...';
  try {
    const reply = await fetch('/upload', {method: 'POST', headers: {'X-Upload': '1'}, body: file});
    if (reply.ok) { location.reload(); return; }
    msg.textContent = 'Could not check that picture. Look at the terminal.';
  } catch (error) {
    msg.textContent = 'Upload failed. Is the dashboard still running?';
  }
  bar.remove();
  busy = false;
}
input.onchange = () => input.files.length && send(input.files[0]);
const drop = document.getElementById('scan');
msg.textContent = 'Choose or drag a JPG or PNG here';
drop.ondragover = event => { event.preventDefault(); drop.classList.add('over'); };
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = event => { event.preventDefault(); drop.classList.remove('over'); send(event.dataTransfer.files[0]); };
// History search and filter.
const find = document.getElementById('find'), only = document.getElementById('only');
if (find) find.oninput = only.onchange = () => {
  let count = 0;
  for (const row of find.closest('.card').querySelectorAll('tr[data-level]')) {
    row.hidden = !(row.cells[0].textContent.includes(find.value.trim()) && (!only.value || row.dataset.level === only.value));
    count += !row.hidden;
  }
  document.getElementById('shown').textContent = count + ' shown';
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
// Round quick-action buttons reuse the controls further down the page.
for (const button of document.querySelectorAll('[data-go]')) button.onclick = () => {
  const target = document.getElementById(button.dataset.go);
  if (button.dataset.go === 'scan') { target.scrollIntoView(); return; }
  if (button.dataset.go === 'number') { target.scrollIntoView({block: 'center'}); target.focus(); return; }
  if (button.dataset.go === 'start') target.closest('.card').scrollIntoView({block: 'center'});
  if (!target.hidden) target.click();
};
// Button sounds, made by the browser itself (no sound files), with an on/off switch.
const mute = document.getElementById('mute');
let quiet = false, audio;
try { quiet = localStorage.getItem('quiet') === '1'; } catch (error) {}
const label = () => mute.textContent = quiet ? '\U0001F507 Sound off' : '\U0001F50A Sound on';
label();
function beep(pitch) {
  if (quiet) return;
  audio = audio || new AudioContext();
  const tone = audio.createOscillator(), volume = audio.createGain(), now = audio.currentTime;
  tone.frequency.setValueAtTime(pitch, now);
  tone.frequency.exponentialRampToValueAtTime(pitch * 1.6, now + 0.08);
  volume.gain.setValueAtTime(0.12, now);
  volume.gain.exponentialRampToValueAtTime(0.001, now + 0.15);
  tone.connect(volume).connect(audio.destination);
  tone.start(now);
  tone.stop(now + 0.16);
}
mute.onclick = () => {
  quiet = !quiet;
  try { localStorage.setItem('quiet', quiet ? '1' : '0'); } catch (error) {}
  label();
};
addEventListener('click', event => {
  if (event.target.tagName !== 'INPUT' && event.target.closest('button, .btn, nav a')) beep(event.target.closest('nav') ? 520 : 420);
});
// Cards further down slide up the first time they scroll into view.
if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
  const reveal = new IntersectionObserver(entries => entries.forEach(entry => {
    const card = entry.target;
    if (!card.dataset.seen) { card.dataset.seen = 'yes'; if (entry.isIntersecting) return reveal.unobserve(card); }
    if (!entry.isIntersecting) return;
    card.animate([{opacity: 0, transform: 'translateY(40px)'}, {opacity: 1, transform: 'none'}], {duration: 600, easing: 'ease-out'});
    reveal.unobserve(card);
  }), {threshold: 0.15});
  document.querySelectorAll('.card').forEach(card => reveal.observe(card));
}
setInterval(() => { if (!busy && !stream && !printing && !find?.value && !only?.value && document.activeElement !== only && ![temp, hum, number, level].includes(document.activeElement)) location.reload(); }, 10000);
</script>"""


# Opening animation: shown once per browser tab, click to skip.
LOGO = "<svg class='logo' viewBox='0 0 64 64' aria-hidden='true'><rect width='64' height='64' rx='18' fill='#0f4d34'/><path d='M12 22V12h10M42 12h10v10M52 42v10H42M22 52H12V42' fill='none' stroke='#5ee0a0' stroke-width='4' stroke-linecap='round'/><ellipse cx='30' cy='35' rx='9' ry='17' transform='rotate(32 30 35)' fill='#fff'/><path d='M34 24c1-9 8-12 16-10-1 9-7 13-16 10z' fill='#5ee0a0'/></svg>"

# Opening animation: shown once per browser tab, with a skip button.
INTRO = """<style>
.logo{width:44px;height:44px;vertical-align:middle;margin-right:10px}
#intro{position:fixed;inset:0;z-index:9;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:14px;text-align:center;
background:radial-gradient(circle,#135c40,#04170e 75%);color:#fff;animation:leave .6s 2.4s forwards}
#intro .logo{width:110px;height:110px;margin:0;animation:zoom 1.2s ease-out}
#intro b{font-size:28px;animation:zoom 1s .3s backwards}#intro i{position:absolute;width:6px;height:12px;border-radius:50%;background:#e9f7d0;opacity:0;animation:floatup 2.4s ease-out}
#intro .load{width:200px;height:4px;background:#fff3;border-radius:4px;overflow:hidden}
#intro .load div{height:100%;background:#5ee0a0;transform-origin:left;animation:fill 2.3s ease-out forwards}
#skip{position:absolute;bottom:40px;background:none;border:1px solid #fff6;color:#fff;border-radius:99px;padding:8px 22px;cursor:pointer}
@keyframes zoom{from{opacity:0;transform:scale(.6)}}@keyframes fill{from{transform:scaleX(0)}}
@keyframes floatup{30%{opacity:.8}to{transform:translateY(-140px) rotate(60deg)}}@keyframes leave{to{opacity:0;visibility:hidden}}
@media(prefers-reduced-motion:reduce){#intro{display:none}}
</style><div id='intro'>""" + "".join(
    f"<i style='left:{8 + n * 7}%;top:{45 + n * 31 % 45}%;animation-delay:{n % 5 / 8}s'></i>" for n in range(13)
) + LOGO + """<b>Grain Pest Monitor</b><span>Intelligent Grain Protection</span><div class='load'><div></div></div><button id='skip'>Skip</button></div>
<script>
(() => {
  const intro = document.getElementById('intro');
  document.getElementById('skip').onclick = () => intro.remove();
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


# Look and feel: soft sky background, dark summary card, round actions, floating menu.
THEME = """.hero,.actions,#mute{display:none}
@media screen{
@import url('https://fonts.googleapis.com/css2?family=Inter+Tight:wght@300;500;700&display=swap');
}
@media screen{
:root{color-scheme:dark;--bg:#04170e;--card:#0b2a1b;--text:#eafff2;--muted:#8fb3a0;--ok:#1fbf6a;--bad:#e0524a}
body,button{font-family:'Inter Tight',Segoe UI,sans-serif}
body{background:radial-gradient(900px 600px at 75% 0,#14663f,transparent),repeating-linear-gradient(115deg,transparent 0 180px,#3dff9a0a 182px,transparent 190px),#04170e;background-attachment:fixed}
main{display:flex;flex-direction:column;max-width:980px;margin:0 auto;padding:16px}
main>h1,main>small{order:-3}main>div:has(#pdf){display:none}h1{font-size:20px;color:#35e58a;margin:6px 0 0}
.card{border:1px solid #35e58a26;border-radius:22px;box-shadow:0 14px 34px #0006;transition:border-color .25s}.card:hover{border-color:#35e58a80}
.btn{border-radius:99px;background:#2ee57f;color:#04170e;font-weight:700;box-shadow:none}
.hero{order:-2;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:16px;margin:26px 0 6px}
.hero h2{margin:0;font-size:clamp(44px,8vw,84px);line-height:1;font-weight:300;letter-spacing:-2px}
.hero h2 span{display:block}.hero h2 span+span{color:#a9d9bd}
.hero b{display:block;font-size:72px;font-weight:500;color:#35e58a;line-height:1}
.go{width:104px;height:104px;border-radius:50%;border:0;background:#fff;color:#04170e;font-weight:700;cursor:pointer;animation:float 3s ease-in-out infinite}
.fresh .hero h2 span{animation:up .8s cubic-bezier(.2,.8,.2,1) backwards}.fresh .hero h2 span:nth-child(2){animation-delay:.15s}.fresh .hero h2 span:nth-child(3){animation-delay:.3s}
@keyframes up{from{opacity:0;transform:translateY(50px)}}@keyframes float{50%{transform:translateY(-8px)}}
.actions{display:flex;order:-1;justify-content:space-around;margin-top:20px;gap:8px}
.actions button{background:none;border:0;cursor:pointer;color:var(--text);font-weight:600}
.actions i{display:grid;place-items:center;width:62px;height:62px;margin:0 auto 6px;border-radius:50%;font-style:normal;font-size:23px;border:1px solid #35e58a66;transition:.2s}
.actions button:hover i{background:#2ee57f;transform:translateY(-4px) scale(1.06)}
nav{background:#04170ed9;backdrop-filter:blur(10px);box-shadow:none;border-bottom:1px solid #35e58a26}
nav a{border:0;border-radius:99px}nav a.on{background:#2ee57f;color:#04170e}nav a.on::after{display:none}
#mute{display:block;background:none;border:1px solid #35e58a66;color:var(--text);border-radius:99px;padding:6px 14px;cursor:pointer}
}
@media(prefers-reduced-motion:reduce){.go,.fresh .hero h2 span{animation:none!important}}"""


BRAND = """@media screen{
:root{color-scheme:light;--bg:#eef8f2;--card:#ffffffd9;--text:#0d2b1f;--muted:#55705f;--ok:#17804f;--bad:#c4403a}
body{background:linear-gradient(160deg,#f8fdfa,#dff2e7) fixed;color:var(--text)}
.card{backdrop-filter:blur(12px);border:1px solid #fff;box-shadow:0 10px 30px #0f4d3418}
nav{background:#ffffffee;border:1px solid #0f4d3422}nav a.on{background:#0f4d34;color:#fff}
.btn{background:#0f4d34;color:#fff}.actions i{background:#fff}.actions button:hover i{background:#bdf0d5}
#mute{color:var(--text);border-color:#0f4d3455}
h1{color:#0f4d34!important}
.hero{background:linear-gradient(135deg,#0f4d34,#04170e)!important;color:#eafff2!important;border-radius:28px;padding:28px}
.hero h2 span{color:#fff!important}.hero h2 span+span{color:#a9e8c6!important}.hero h2{font-size:clamp(30px,6vw,52px)!important}}
#scan.over{outline:3px dashed #17804f}#preview{display:block;max-width:220px;max-height:160px;border-radius:12px;margin-top:12px}
.working{height:6px;margin-top:10px;border-radius:6px;background:linear-gradient(90deg,#cdeedc,#17804f,#cdeedc);background-size:200%;animation:flow 1s linear infinite}
@keyframes flow{to{background-position:-200%}}
.filters input,.filters select{padding:8px;border-radius:10px;border:1px solid #8886;margin:0 8px 12px 0;font:inherit}
.scroll{max-height:360px;overflow:auto}"""


def history_card(everything):
    """Searchable table of every saved reading, newest first."""
    lines = ""
    for r in everything[::-1][:500]:
        count = int(r["count"])
        level, _, shade = risk(count)
        lines += (f"<tr data-level='{level}'><td>{r['time'].replace('T', ' ')}</td><td>{count}</td>"
                  f"<td style='color:{shade}'><b>{level}</b></td></tr>")
    return ("<div class='card'><h2>Detection history</h2><div class='filters'>"
            "<input type='search' id='find' placeholder='Search date, e.g. 2026-12-31' aria-label='Search by date'>"
            "<select id='only' aria-label='Filter by risk'><option value=''>All levels</option><option>Safe</option>"
            "<option>Watch</option><option>Danger</option></select><small id='shown'></small></div>"
            "<div class='scroll'><table><tr><th>Time</th><th>Count</th><th>Risk</th></tr>"
            f"{lines}</table></div></div>")


# Slow rice grains and leaves drifting behind the dashboard.
BACKGROUND = """<style>
#drift{position:fixed;inset:0;z-index:-1;overflow:hidden;pointer-events:none}
#drift i{position:absolute;top:100%;width:11px;height:26px;border-radius:50%;background:#d9b866;opacity:.45;animation:drift linear infinite}
#drift i:nth-child(3n){width:22px;height:22px;border-radius:0 100%;background:#2fae72;opacity:.3}
@keyframes drift{to{transform:translate(60px,-120vh) rotate(300deg)}}
@media print{#drift{display:none}}@media(prefers-reduced-motion:reduce){#drift{display:none}}
</style><div id='drift' aria-hidden='true'>""" + "<i></i>" * 24 + """</div>
<script>
// Positions come from the clock, so the movement does not restart when the page refreshes.
document.querySelectorAll('#drift i').forEach((el, n) => {
  const seconds = 18 + n * 7 % 17;
  el.style.left = (n * 41 % 100) + '%';
  el.style.animationDuration = seconds + 's';
  el.style.animationDelay = -((Date.now() / 1000 + n * 5.3) % seconds) + 's';
});
</script>"""


# Light and dark switch. The choice is remembered in this browser.
MODE = """<style>
#theme{background:none;border:1px solid #8887;color:var(--text);border-radius:99px;padding:6px 14px;cursor:pointer;font:inherit}
@media screen{
:root[data-theme=dark]{color-scheme:dark;--bg:#06140e;--card:#0e2519e6;--text:#eafff2;--muted:#9bbcaa;--ok:#1fbf6a;--bad:#e0524a}
[data-theme=dark] body{background:linear-gradient(160deg,#0a1f15,#030b07) fixed}
[data-theme=dark] .card{border-color:#35e58a26;box-shadow:0 10px 30px #0008}
[data-theme=dark] nav{background:#06140eee;border-color:#35e58a33}
[data-theme=dark] nav a.on,[data-theme=dark] .btn{background:#2ee57f;color:#04170e}
[data-theme=dark] .actions i{background:#0e2519}[data-theme=dark] .actions button:hover i{background:#1c5c3c}
[data-theme=dark] h1{color:#a9e8c6!important}
[data-theme=dark] #mute{color:var(--text)}
select,.filters input{background:var(--card);color:var(--text)}}
@media screen and (min-width:800px){
body{padding-left:190px;padding-bottom:0}
nav{position:fixed;top:0;bottom:0;left:0;right:auto;transform:none;width:190px;max-width:none;flex-direction:column;flex-wrap:nowrap;
justify-content:flex-start;align-items:stretch;gap:8px;padding:20px 14px;border-radius:0;overflow-y:auto}
nav a{display:flex;gap:10px;align-items:center;text-align:left;font-size:15px;padding:11px 14px}
nav a span{display:inline;font-size:19px}
#mute{margin-top:auto}}
@media screen and (max-width:799px){nav{flex-wrap:wrap!important;width:96%!important;border-radius:22px!important}}
@media screen{
#settings,#settings~.card{background:#ffffff40;backdrop-filter:blur(3px);-webkit-backdrop-filter:blur(3px);border:1px solid #17804f55;box-shadow:none}
[data-theme=dark] #settings,[data-theme=dark] #settings~.card{background:#ffffff0a;border-color:#7dffb840;box-shadow:none}
#settings~.card input,#settings input{background:transparent}
.grid .card{background:#ffffff40;backdrop-filter:blur(3px);-webkit-backdrop-filter:blur(3px);border:1px solid #17804f55;box-shadow:none}
[data-theme=dark] .grid .card{background:#ffffff0a;border-color:#7dffb840;box-shadow:none}}
@media screen{
html body .card,html body #settings,html body nav{--text:#eafff2;--muted:#a9d4bd;--card:#0f3d2a;color:var(--text);color-scheme:dark;
background:linear-gradient(135deg,#0f4d34,#04170e)!important;border-color:#5ee0a040!important}
html body .card a.btn,html body .card .btn{background:#2ee57f;color:#04170e}
html body .grid .card,html body #settings,html body #settings~.card{
background:linear-gradient(135deg,#0f4d34b3,#04170eb3)!important;backdrop-filter:blur(3px);-webkit-backdrop-filter:blur(3px);
border:1px solid #5ee0a066!important;box-shadow:none;--muted:#e3f7ec}
html body nav a{color:#eafff2}html body nav a.on{background:#2ee57f;color:#04170e}
html body nav #mute,html body nav #theme{color:#eafff2;border-color:#5ee0a066}}
</style>
<script>
try { document.documentElement.dataset.theme = sessionStorage.getItem('theme') || 'dark'; } catch (error) {}
addEventListener('DOMContentLoaded', () => {
  const button = document.createElement('button');
  button.id = 'theme';
  const label = () => button.textContent = document.documentElement.dataset.theme === 'dark' ? '\\u2600\\uFE0F Light' : '\\uD83C\\uDF19 Dark';
  button.onclick = () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try { sessionStorage.setItem('theme', next); } catch (error) {}
    label();
  };
  label();
  document.querySelector('nav').append(button);
});
</script>"""


def page():
    everything = storage.history(10 ** 9)
    rows = everything[-30:]
    if not rows:
        body = "<div class='card'>No readings yet. Upload a photo.</div>"
    else:
        counts = [int(r["count"]) for r in rows]
        now = counts[-1]
        level, advice, shade = risk(now)
        body = (
            f"<div class='hero'><h2><span>Find pests</span><span>before they</span><span>spread.</span></h2>"
            "<button class='go' data-go='scan'>Explore!</button>"
            f"<div><b>{now}</b>insects in latest photo</div></div>"
            "<div class='actions'><button data-go='file'><i>&#10548;&#65039;</i>Upload</button><button data-go='start'><i>&#128247;</i>Camera</button>"
            "<button data-go='pdf'><i>&#128196;</i>Report</button><button data-go='number'><i>&#128222;</i>Call</button></div>"
            f"<div class='status{' danger' if level == 'Danger' else ''}' style='background:{shade}'>{level}: {advice}</div>"
            f"<div class='grid'>"
            + card("Latest count", now) + card("Since last photo", change(counts))
            + card("Highest (recent)", max(counts))
            + card("Average (recent)", f"{sum(counts) / len(counts):.1f}")
            + card("Warning level", config.THRESHOLD)
            + card("Total insects detected", sum(int(r["count"]) for r in everything))
            + card("Total photos analysed", len(everything))
            + card("Safe scans", sum(int(r["count"]) == 0 for r in everything))
            + card("Danger scans", sum(int(r["count"]) >= config.THRESHOLD for r in everything))
            + card("Latest scan", rows[-1]["time"][11:16])
            + "</div><div class='card'><h2>Latest photo</h2><img src='/latest.jpg' alt='Latest sample'></div>"
            "<div class='graphs' id='history'>"
            f"<div class='card'><h2>Counts per photo (bar graph)</h2>{bars(rows, counts)}</div>"
            f"<div class='card'><h2>Count trend (line graph)</h2>{trend(rows, counts)}</div></div>"
            + history_card(everything)
            + "<div class='card' id='reports'><h2>Reports</h2>"
            f"<p>{len(everything)} photos analysed, {sum(int(r['count']) for r in everything)} insects counted. "
            f"Latest scan: {rows[-1]['time'].replace('T', ' ')} ({level}).</p>"
            "<button class='btn' data-go='pdf'>Save PDF report</button></div>")
    return ("<!doctype html><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Grain Pest Monitor</title><style>{STYLE}{THEME}{BRAND}</style>{INTRO}{BACKGROUND}{MODE}"
            "<nav><a href='#home'><span>&#127968;</span> Home</a><a href='#scan'><span>&#128247;</span> Scan</a><a href='#history'><span>&#128200;</span> History</a><a href='#reports'><span>&#128196;</span> Reports</a><a href='#settings'><span>&#9881;&#65039;</span> Settings</a><button id='mute'></button></nav>"
            f"<main><h1 id='home'>{LOGO}Grain Pest Monitor</h1><small>Stored rice and wheat</small>"
            "<div><button class='btn' id='pdf' style='margin-top:12px'>&#128196; Save PDF report</button></div><small class='printonly' id='when'></small>"
            ""
            f"{UPLOAD}{body}{tools()}</main>{SCRIPT}")


# Online hosts give the port in PORT. APP_PASSWORD protects every change; anyone can view.
PORT = int(os.getenv("PORT", config.PORT))
PASSWORD = os.getenv("APP_PASSWORD", "")


SIGN_IN = """<a href='/login' style='position:fixed;top:12px;right:12px;z-index:60;padding:9px 16px;border-radius:99px;
background:#f2c14e;color:#2b2100;font:600 14px sans-serif;text-decoration:none'>Owner sign in</a>
<script>
(() => {
  const send = window.fetch.bind(window);
  window.fetch = async (url, options) => {
    const reply = await send(url, options);
    if (reply.status === 401) location.href = '/login';
    return reply;
  };
})();
</script>"""


class Handler(BaseHTTPRequestHandler):
    def parse_request(self):
        """Asks for the password before changes. Viewing is public."""
        if not super().parse_request():
            return False
        if not PASSWORD or (self.command != "POST" and self.path != "/login"):
            return True
        try:
            kind, coded = self.headers.get("Authorization", "").split(" ", 1)
            given = base64.b64decode(coded).split(b":", 1)[1]
            if kind == "Basic" and hmac.compare_digest(given, PASSWORD.encode()):
                return True
        except (ValueError, IndexError):
            pass
        if self.command == "POST":  # read the upload first, so the browser gets the reply
            size = self.headers.get("Content-Length", "0")
            if size.isdigit() and int(size) <= 15_000_000:
                self.rfile.read(int(size))
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Grain Pest Monitor", charset="UTF-8"')
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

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
        elif path == "/login":
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()
        elif path == "/":
            html = page() + (SIGN_IN if PASSWORD else "")
            self.reply(html.encode(), "text/html; charset=utf-8")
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
    if os.getenv("RENDER") and not PASSWORD:
        raise SystemExit("Set APP_PASSWORD before putting this online.")
    print("Mode:", "trained model" if detector.key else "basic (dark spots)")
    print(f"Dashboard running at http://localhost:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
