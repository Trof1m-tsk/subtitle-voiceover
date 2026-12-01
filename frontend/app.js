import { squareToQuad, quadToSquare, rectify, regionBounds } from './homography.js';

// ---------- settings (persisted per browser) ----------
const DEFAULTS = {
  corners: [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], // normalized video coords
  region: { x0: 0.10, x1: 0.90, y0: 0.74, y1: 0.98 },          // normalized TV coords
  // Voice per role. 'device' = phone's built-in speech synthesis, otherwise a server voice id ('el:...').
  voices: { arthur: '', male: '', female: '' },
  voicesChosen: {},
  deviceVoice: '',      // name of the phone voice (empty = best Russian voice found)
  deviceVoiceChosen: false,
  rate: 10,
  pitch: 100,           // phone voice pitch, % (lower = deeper)
  volume: 100,
  interval: 150,
};
const STORAGE_KEY = 'subtitle-voiceover:v1';

function loadSettings() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) return { ...structuredClone(DEFAULTS), ...JSON.parse(raw) };
  } catch { /* storage unavailable */ }
  return structuredClone(DEFAULTS);
}
function saveSettings() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(S)); } catch { /* ignore */ }
}
const S = loadSettings();
const ROLES = { arthur: 'Артур', male: 'мужчина', female: 'женщина' };
const TEST_LINES = {
  arthur: 'Датч, у меня плохое предчувствие насчёт всего этого.',
  male: 'Артур, сынок, нам нужно поговорить. Наедине.',
  female: 'Мистер Морган, вы опять с головы до ног в грязи.',
};
// Faster polling catches short lines: move old saved values to the new default once.
if (S.intervalVersion !== 2) {
  if (S.interval > 200) S.interval = 150;
  S.intervalVersion = 2;
  saveSettings();
}
// Migrate from the single-voice version.
if (S.voice && !S.voices.male) {
  S.voices = { arthur: '', male: S.voice, female: '' };
  delete S.voice;
}
// Repair a collapsed subtitle box (too thin to hold even one line of subtitles).
if (!(S.region.y1 - S.region.y0 >= 0.12) || !(S.region.x1 - S.region.x0 >= 0.2)) {
  S.region = structuredClone(DEFAULTS.region);
  saveSettings();
}

// ---------- tuning ----------
const STRIP_WIDTH = 800;      // px of the rectified strip sent to the backend
const MASK_STEP = 2;           // signature = binary bright-pixel mask sampled every MASK_STEP px
const BRIGHT_LUM = 160;        // camera rarely sees TV white as pure 255
const STABLE_RATIO = 0.12;     // mask changed less than this vs previous frame => image settled
const CHANGED_RATIO = 0.15;    // mask changed more than this vs last sent strip => new subtitle
const LETTER_CONTRAST = 70;    // a letter cell has a neighbour at least this much darker
const MIN_LETTER_RATIO = 0.004; // share of letter-like cells in the strip needed to call it text
const MAX_TEXT_BAND = 0.6;     // 80% of letter-like cells must fit into this share of rows
const MAX_LETTER_RUN = 12;     // average horizontal run of letter cells (in cells); a horizon is much longer
const HEARTBEAT_MS = 5000;     // safety net: resend while text is on screen and the strip changed a bit
const TV_ASPECT = 16 / 9;

// ---------- elements ----------
const $ = (id) => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), stripCanvas = $('strip');
const statusEl = $('status'), statsEl = $('stats'), logEl = $('log');
const btnCamera = $('btnCamera'), btnStart = $('btnStart');
const btnLock = $('btnLock'), btnReset = $('btnReset');

const cropCanvas = document.createElement('canvas');
const cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });
const stripCtx = stripCanvas.getContext('2d', { willReadFrequently: true });
const overlayCtx = overlay.getContext('2d');

// ---------- state ----------
let stream = null;
let running = false;
let inFlight = false;
let prevSig = null;
let lastSentSig = null;
// Lines voiced recently (sent to the server so it skips them). Entries expire, so a line that
// genuinely repeats later in the game ("Да.") is voiced again.
let recentTexts = []; // [{ text, t }]
const RECENT_MS = 20000;
function rememberTexts(texts) {
  const now = Date.now();
  for (const text of texts || []) if (text) recentTexts.push({ text, t: now });
  recentTexts = recentTexts.filter((r) => now - r.t < RECENT_MS).slice(-12);
}
function normLine(s) {
  return (s || '').toLowerCase().replace(/ё/g, 'е').replace(/[^\p{L}\p{N}\s]/gu, '').replace(/\s+/g, ' ').trim();
}
function bigrams(s) {
  const out = new Map();
  for (let i = 0; i < s.length - 1; i++) { const b = s.slice(i, i + 2); out.set(b, (out.get(b) || 0) + 1); }
  return out;
}
// Same subtitle line despite small OCR differences.
function sameLine(a, b) {
  a = normLine(a); b = normLine(b);
  if (!a || !b) return false;
  if (a === b) return true;
  const [short, long] = a.length <= b.length ? [a, b] : [b, a];
  if (long.includes(short) && short.length >= 0.7 * long.length) return true;
  const A = bigrams(a), B = bigrams(b);
  let inter = 0;
  for (const [k, v] of A) inter += Math.min(v, B.get(k) || 0);
  return (2 * inter) / (a.length - 1 + b.length - 1) >= 0.85;
}
function recentList() {
  const now = Date.now();
  return recentTexts.filter((r) => now - r.t < RECENT_MS).map((r) => r.text);
}
let wakeLock = null;
let audioCtx = null, gainNode = null;
const audioQueue = [];
let playing = false;
let tickTimer = null;
let sentCount = 0;
let lastStatus = '';
let lastSendTime = 0;
let candidate = null; // { sig, img } newest unsettled frame with new text

function setStatus(text, cls = '') {
  statusEl.textContent = text;
  statusEl.className = 'status ' + cls;
}

// ---------- controls ----------
function bindRange(id, get, set, fmt) {
  const input = $(id), out = input.parentElement.querySelector('output');
  input.value = get();
  out.textContent = fmt(get());
  input.addEventListener('input', () => {
    set(Number(input.value));
    out.textContent = fmt(Number(input.value));
    saveSettings();
    drawOverlay();
  });
}
const pct = (v) => `${Math.round(v)}%`;
bindRange('sx0', () => S.region.x0 * 100, (v) => { S.region.x0 = Math.min(v / 100, S.region.x1 - 0.03); }, pct);
bindRange('sx1', () => S.region.x1 * 100, (v) => { S.region.x1 = Math.max(v / 100, S.region.x0 + 0.03); }, pct);
bindRange('sy0', () => S.region.y0 * 100, (v) => { S.region.y0 = Math.min(v / 100, S.region.y1 - 0.01); }, pct);
bindRange('sy1', () => S.region.y1 * 100, (v) => { S.region.y1 = Math.max(v / 100, S.region.y0 + 0.01); }, pct);
function syncRegionInputs() {
  for (const [id, key] of [['sx0', 'x0'], ['sx1', 'x1'], ['sy0', 'y0'], ['sy1', 'y1']]) {
    const input = $(id);
    input.value = S.region[key] * 100;
    input.parentElement.querySelector('output').textContent = pct(S.region[key] * 100);
  }
}
bindRange('rate', () => S.rate, (v) => { S.rate = v; }, (v) => `${v > 0 ? '+' : ''}${v}%`);
bindRange('pitch', () => S.pitch, (v) => { S.pitch = v; }, (v) => `${v}%`);
bindRange('volume', () => S.volume, (v) => { S.volume = v; if (gainNode) gainNode.gain.value = v / 100; }, (v) => `${v}%`);
bindRange('interval', () => S.interval, (v) => { S.interval = v; }, (v) => `${v}`);
for (const role of Object.keys(ROLES)) {
  $('voice_' + role).addEventListener('change', (e) => {
    S.voices[role] = e.target.value;
    S.voicesChosen[role] = true;
    saveSettings();
    updateVoiceRow();
  });
}
$('deviceVoice').addEventListener('change', (e) => {
  S.deviceVoice = e.target.value;
  S.deviceVoiceChosen = true; // user picked it explicitly: don't auto-switch to an enhanced voice
  saveSettings();
});

function updateVoiceRow() {
  const usesDevice = Object.values(S.voices).includes('device');
  $('deviceVoiceRow').hidden = !usesDevice;
  $('pitchRow').hidden = !usesDevice;
}

// Phone voices (Web Speech API). The list loads asynchronously on some browsers.
function russianVoices() {
  if (!('speechSynthesis' in window)) return [];
  return speechSynthesis.getVoices().filter((v) => v.lang.toLowerCase().startsWith('ru'));
}
function fillDeviceVoices() {
  const sel = $('deviceVoice');
  const voices = russianVoices();
  sel.innerHTML = '';
  if (!voices.length) {
    sel.append(new Option('русских голосов нет', ''));
    return;
  }
  // Enhanced/premium voices sound noticeably better: put them first and pick one by default.
  const isGood = (v) => /enhanced|premium|улучш|высок/i.test(v.name) || (v.voiceURI || '').includes('.enhanced') || (v.voiceURI || '').includes('.premium');
  voices.sort((a, b) => Number(isGood(b)) - Number(isGood(a)));
  for (const v of voices) sel.append(new Option(isGood(v) ? `★ ${v.name}` : v.name, v.name));
  const saved = voices.find((v) => v.name === S.deviceVoice);
  if (!saved || (!S.deviceVoiceChosen && !isGood(saved))) S.deviceVoice = voices[0].name;
  sel.value = S.deviceVoice;
  saveSettings();
}
if ('speechSynthesis' in window) {
  fillDeviceVoices();
  speechSynthesis.addEventListener?.('voiceschanged', fillDeviceVoices);
}
updateVoiceRow();

// Server voices (ElevenLabs, Azure) come from the backend; the phone voice is always available.
async function loadServerVoices() {
  let list = [];
  try {
    list = (await api('api/voices')).voices || [];
  } catch (err) {
    addLog({ error: 'список голосов: ' + err.message });
  }
  const ok = list.filter((v) => v.id);
  const ids = ok.map((v) => v.id);
  const males = ok.filter((v) => v.gender === 'male').map((v) => v.id);
  const females = ok.filter((v) => v.gender === 'female').map((v) => v.id);
  // Preferred ElevenLabs voices by name: deep Brian for Arthur, a brighter younger male voice for
  // everybody else (so Arthur is always recognizable), any female voice for women.
  const byName = (names, pool) => {
    for (const n of names) {
      const v = ok.find((x) => pool.includes(x.id) && x.name.toLowerCase().startsWith(n.toLowerCase()));
      if (v) return v.id;
    }
    return undefined;
  };
  const arthur = byName(['Brian'], males) || males[0];
  const otherMale = byName(['Liam', 'Will', 'Charlie', 'Chris', 'Eric', 'Callum'], males.filter((id) => id !== arthur))
    || males.find((id) => id !== arthur);
  const defaults = {
    arthur: arthur || ids[0] || 'device',
    male: otherMale || arthur || ids[0] || 'device',
    female: byName(['Sarah', 'Jessica', 'Laura', 'Alice', 'Matilda', 'Lily'], females) || females[0] || ids[0] || 'device',
  };
  for (const role of Object.keys(ROLES)) {
    const sel = $('voice_' + role);
    sel.innerHTML = '';
    sel.append(new Option('Голос телефона', 'device'));
    for (const v of list) {
      const opt = new Option((v.gender === 'male' ? '♂ ' : v.gender === 'female' ? '♀ ' : '') + v.name, v.id);
      opt.disabled = !v.id;
      sel.append(opt);
    }
    const cur = S.voices[role];
    if (S.voiceDefaultsVersion !== 2 && !S.voicesChosen[role]) S.voices[role] = '';
    if (S.voices[role] !== 'device' && !ids.includes(S.voices[role])) {
      S.voices[role] = S.voicesChosen[role] && cur ? 'device' : defaults[role];
    }
    sel.value = S.voices[role];
  }
  S.voiceDefaultsVersion = 2;
  saveSettings();
  updateVoiceRow();
}

const rateParam = (extra = 0) => {
  const r = S.rate + extra;
  return `${r >= 0 ? '+' : ''}${r}%`;
};
// Extra speed (in %) while lines are waiting: +10% per waiting line, up to +30%.
function catchUpPercent() {
  const backlog = audioQueue.length + inFlightCount + stripQueue.length;
  return Math.min(30, Math.max(0, backlog - 1) * 10);
}

// ---------- API with access token ----------
const TOKEN_KEY = 'subtitle-voiceover:token';
let accessToken = '';
try { accessToken = localStorage.getItem(TOKEN_KEY) || ''; } catch { /* ignore */ }

async function api(path, form) {
  for (let attempt = 0; attempt < 2; attempt++) {
    const res = await fetch(path, { method: form ? 'POST' : 'GET', body: form, headers: { 'X-Access-Token': accessToken } });
    if (res.status === 401 && attempt === 0) {
      const t = window.prompt('Пароль доступа к озвучке:');
      if (!t) throw new Error('нужен пароль');
      accessToken = t.trim();
      try { localStorage.setItem(TOKEN_KEY, accessToken); } catch { /* ignore */ }
      continue;
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || data.detail || res.statusText);
    return data;
  }
  throw new Error('неверный пароль');
}

// ---------- camera ----------
async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } },
    });
  } catch (err) {
    setStatus('нет доступа к камере: ' + err.message, 'error');
    return;
  }
  video.srcObject = stream;
  await video.play().catch(() => {});
  await new Promise((r) => (video.videoWidth ? r() : video.addEventListener('loadedmetadata', r, { once: true })));
  btnCamera.hidden = true;
  btnStart.disabled = false;
  const s = stream.getVideoTracks()[0].getSettings();
  setStatus(`камера ${s.width}×${s.height}`);
  resizeOverlay();
  scheduleTick();
}

btnLock.addEventListener('click', async () => {
  const track = stream?.getVideoTracks()[0];
  if (!track) return;
  const caps = track.getCapabilities ? track.getCapabilities() : {};
  const advanced = [];
  if (caps.exposureMode?.includes('manual')) advanced.push({ exposureMode: 'manual' });
  if (caps.focusMode?.includes('manual')) advanced.push({ focusMode: 'manual' });
  if (caps.whiteBalanceMode?.includes('manual')) advanced.push({ whiteBalanceMode: 'manual' });
  if (!advanced.length) {
    setStatus('браузер не даёт зафиксировать экспозицию', 'error');
    return;
  }
  try {
    await track.applyConstraints({ advanced });
    setStatus('экспозиция и фокус зафиксированы');
  } catch (err) {
    setStatus('не удалось: ' + err.message, 'error');
  }
});

// ---------- overlay & corner dragging ----------
function resizeOverlay() {
  const dpr = window.devicePixelRatio || 1;
  overlay.width = overlay.clientWidth * dpr;
  overlay.height = overlay.clientHeight * dpr;
  drawOverlay();
}
new ResizeObserver(resizeOverlay).observe($('stage'));

function drawOverlay() {
  const ctx = overlayCtx, W = overlay.width, H = overlay.height;
  ctx.clearRect(0, 0, W, H);
  if (!stream) return;
  const pts = S.corners.map(([x, y]) => [x * W, y * H]);
  const dpr = window.devicePixelRatio || 1;

  ctx.lineWidth = 2 * dpr;
  ctx.strokeStyle = '#ffcc00';
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
  ctx.stroke();

  const map = squareToQuad(pts);
  const r = S.region;
  const box = [map(r.x0, r.y0), map(r.x1, r.y0), map(r.x1, r.y1), map(r.x0, r.y1)];
  ctx.strokeStyle = '#3ddc84';
  ctx.beginPath();
  box.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
  ctx.stroke();

  // Handles in the middle of the green box's edges.
  ctx.fillStyle = 'rgba(61, 220, 132, 0.9)';
  const mid = (u, v) => map(u, v);
  for (const [x, y] of [mid((r.x0 + r.x1) / 2, r.y0), mid((r.x0 + r.x1) / 2, r.y1), mid(r.x0, (r.y0 + r.y1) / 2), mid(r.x1, (r.y0 + r.y1) / 2)]) {
    ctx.fillRect(x - 9 * dpr, y - 4 * dpr, 18 * dpr, 8 * dpr);
  }

  ctx.fillStyle = 'rgba(255, 204, 0, 0.85)';
  for (const [x, y] of pts) {
    ctx.beginPath();
    ctx.arc(x, y, 12 * dpr, 0, Math.PI * 2);
    ctx.fill();
  }
}

// Dragging: a yellow corner (TV outline), an edge of the green subtitle box, or the whole box.
let drag = null; // { kind: 'corner', i } | { kind: 'edge', edge } | { kind: 'box', u, v, r }
const clamp01 = (v) => Math.min(1, Math.max(0, v));

function pointerToTV(e) {
  const rect = overlay.getBoundingClientRect();
  const px = (e.clientX - rect.left) / rect.width, py = (e.clientY - rect.top) / rect.height;
  const inv = quadToSquare(S.corners);
  return { px, py, rect, uv: inv(px, py) };
}

overlay.addEventListener('pointerdown', (e) => {
  if (!stream) return;
  const { px, py, rect, uv: [u, v] } = pointerToTV(e);

  // 1) Corners have priority.
  let best = -1, bestD = Infinity;
  S.corners.forEach(([x, y], i) => {
    const d = Math.hypot((x - px) * rect.width, (y - py) * rect.height);
    if (d < bestD) { bestD = d; best = i; }
  });
  if (bestD < 40) drag = { kind: 'corner', i: best };

  // 2) Edges / inside of the green box (tolerance ~25 px converted to TV units).
  if (!drag && Number.isFinite(u)) {
    const r = S.region;
    const map = squareToQuad(S.corners);
    const [ax, ay] = map(0, 0), [bx, by] = map(1, 1);
    const tvW = Math.abs(bx - ax) * rect.width || 1, tvH = Math.abs(by - ay) * rect.height || 1;
    const tu = 25 / tvW, tv = 25 / tvH;
    const inX = u > r.x0 - tu && u < r.x1 + tu, inY = v > r.y0 - tv && v < r.y1 + tv;
    if (inX && Math.abs(v - r.y0) < tv) drag = { kind: 'edge', edge: 'y0' };
    else if (inX && Math.abs(v - r.y1) < tv) drag = { kind: 'edge', edge: 'y1' };
    else if (inY && Math.abs(u - r.x0) < tu) drag = { kind: 'edge', edge: 'x0' };
    else if (inY && Math.abs(u - r.x1) < tu) drag = { kind: 'edge', edge: 'x1' };
    else if (u > r.x0 && u < r.x1 && v > r.y0 && v < r.y1) drag = { kind: 'box', u, v, r: { ...r } };
  }
  if (drag) {
    overlay.setPointerCapture(e.pointerId);
    e.preventDefault();
  }
});

overlay.addEventListener('pointermove', (e) => {
  if (!drag) return;
  const { px, py, uv: [u, v] } = pointerToTV(e);
  const r = S.region, MIN = 0.03;
  if (drag.kind === 'corner') {
    S.corners[drag.i] = [clamp01(px), clamp01(py)];
  } else if (Number.isFinite(u)) {
    if (drag.kind === 'edge') {
      if (drag.edge === 'y0') r.y0 = Math.min(clamp01(v), r.y1 - MIN);
      if (drag.edge === 'y1') r.y1 = Math.max(clamp01(v), r.y0 + MIN);
      if (drag.edge === 'x0') r.x0 = Math.min(clamp01(u), r.x1 - MIN);
      if (drag.edge === 'x1') r.x1 = Math.max(clamp01(u), r.x0 + MIN);
    } else {
      const o = drag.r, w = o.x1 - o.x0, h = o.y1 - o.y0;
      const nx0 = Math.min(1 - w, Math.max(0, o.x0 + (u - drag.u)));
      const ny0 = Math.min(1 - h, Math.max(0, o.y0 + (v - drag.v)));
      Object.assign(r, { x0: nx0, x1: nx0 + w, y0: ny0, y1: ny0 + h });
    }
    syncRegionInputs();
  }
  drawOverlay();
});
const endDrag = () => { if (drag) { drag = null; saveSettings(); } };
overlay.addEventListener('pointerup', endDrag);
overlay.addEventListener('pointercancel', endDrag);

btnReset.addEventListener('click', () => {
  S.corners = structuredClone(DEFAULTS.corners);
  saveSettings();
  drawOverlay();
});

// ---------- frame processing ----------
function captureStrip() {
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) return null;
  const map = squareToQuad(S.corners.map(([x, y]) => [x * vw, y * vh]));
  const r = S.region;

  const b = regionBounds(map, r, vw, vh);
  if (cropCanvas.width !== b.w || cropCanvas.height !== b.h) {
    cropCanvas.width = b.w;
    cropCanvas.height = b.h;
  }
  cropCtx.drawImage(video, b.x, b.y, b.w, b.h, 0, 0, b.w, b.h);
  const src = cropCtx.getImageData(0, 0, b.w, b.h);

  const outH = Math.max(16, Math.round(STRIP_WIDTH * ((r.y1 - r.y0) / (r.x1 - r.x0)) / TV_ASPECT));
  if (stripCanvas.width !== STRIP_WIDTH || stripCanvas.height !== outH) {
    stripCanvas.width = STRIP_WIDTH;
    stripCanvas.height = outH;
  }
  const out = stripCtx.createImageData(STRIP_WIDTH, outH);
  rectify(src, b.x, b.y, map, r, out);
  stripCtx.putImageData(out, 0, 0);
  return out;
}

// Text-mask signature: a downscaled binary mask of bright (subtitle) pixels.
// Two different lines of the same length in the same place still differ pixel by pixel,
// while camera jitter only moves letters by a pixel or so, which the comparison tolerates.
function signature(img) {
  const { width: W, height: H, data } = img;
  const w = Math.ceil(W / MASK_STEP), h = Math.ceil(H / MASK_STEP);
  const mask = new Uint8Array(w * h);   // bright = possible subtitle letters
  const lumGrid = new Uint8Array(w * h);
  let count = 0;
  for (let y = 0, my = 0; y < H; y += MASK_STEP, my++) {
    for (let x = 0, mx = 0; x < W; x += MASK_STEP, mx++) {
      const o = (y * W + x) * 4;
      const lum = 0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2];
      lumGrid[my * w + mx] = lum;
      if (lum > BRIGHT_LUM) { mask[my * w + mx] = 1; count++; }
    }
  }
  // Letters are thin bright strokes: a bright cell has a clearly darker cell within 2 cells.
  // Big bright areas (sky, snow, fire) have no such neighbours inside them.
  const rowEdged = new Uint32Array(h);
  const edgedMask = new Uint8Array(w * h);
  let edged = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!mask[i]) continue;
      const limit = lumGrid[i] - LETTER_CONTRAST;
      let near = false;
      for (let dy = -2; dy <= 2 && !near; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -2; dx <= 2; dx++) {
          const xx = x + dx;
          if (xx >= 0 && xx < w && lumGrid[yy * w + xx] < limit) { near = true; break; }
        }
      }
      if (near) { edged++; rowEdged[y]++; edgedMask[i] = 1; }
    }
  }
  // Subtitles sit in one or two horizontal lines: most letter-like cells fall into few rows.
  // Sparkles on grass or water are spread over the whole strip.
  let band = 1;
  if (edged) {
    const rows = [...rowEdged].sort((a, b) => b - a);
    let acc = 0, n = 0;
    while (acc < edged * 0.8 && n < rows.length) acc += rows[n++];
    band = n / h;
  }
  // Letters are short strokes; a horizon or a roof edge is one long contrasting line.
  let runs = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (edgedMask[y * w + x] && (x === 0 || !edgedMask[y * w + x - 1])) runs++;
    }
  }
  const meanRun = runs ? edged / runs : 0;
  const brightRatio = count / (w * h);
  const letterRatio = edged / (w * h);
  const textLike = letterRatio >= MIN_LETTER_RATIO && band <= MAX_TEXT_BAND && meanRun <= MAX_LETTER_RUN;
  return { sig: { mask, w, h, count }, brightRatio, letterRatio, band, meanRun, textLike };
}

// Share of bright pixels in `a` with no bright pixel of `b` within 1 cell (and vice versa).
// 0 = same text, ~1 = completely different text. Infinity if not comparable.
function sigDiff(a, b) {
  if (!a || !b || a.w !== b.w || a.h !== b.h) return Infinity;
  if (!a.count && !b.count) return 0;
  const unmatched = (p, q) => {
    let n = 0;
    const { w, h } = p;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (!p.mask[y * w + x]) continue;
        let found = false;
        for (let dy = -1; dy <= 1 && !found; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= h) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx;
            if (xx >= 0 && xx < w && q.mask[yy * w + xx]) { found = true; break; }
          }
        }
        if (!found) n++;
      }
    }
    return n;
  };
  return (unmatched(a, b) + unmatched(b, a)) / (a.count + b.count);
}

function scheduleTick() {
  clearTimeout(tickTimer);
  tickTimer = setTimeout(tick, running ? S.interval : 500);
}

function tick() {
  try {
    const img = captureStrip();
    if (img) {
      const { sig, letterRatio, band, textLike } = signature(img);
      const frameDiff = sigDiff(sig, prevSig);
      const sentDiff = sigDiff(sig, lastSentSig);
      prevSig = sig;

      const stable = frameDiff < STABLE_RATIO;
      const changed = sentDiff > CHANGED_RATIO;
      // Only strips that look like subtitles ever go to the model: no text on screen = no requests.
      const hasText = textLike;
      // Safety net for a change the detector missed: only if the strip changed at least a little
      // since the last send (an unchanged subtitle or scene never triggers a request).
      const heartbeat = hasText && sentDiff > STABLE_RATIO / 2 && Date.now() - lastSendTime > HEARTBEAT_MS;

      let wait = '';
      if (!running) wait = 'не запущено';
      else if (!hasText) wait = inFlight ? 'жду ответ сервера' : 'не шлю: не похоже на субтитры';
      else if (!stable && !heartbeat) wait = 'картинка ещё меняется';
      else if (!changed && !heartbeat) wait = inFlight ? 'жду ответ сервера' : 'без изменений';

      if (running) {
        // 1) A frame with new text that hasn't settled yet is kept as a candidate.
        // 2) If it settles: send it. If it vanishes or is replaced before settling: send the candidate
        //    anyway, so lines shown for a fraction of a second are not lost.
        const fresh = hasText && changed;
        if (candidate && (!fresh || sigDiff(candidate.sig, sig) > CHANGED_RATIO)) {
          if (sigDiff(candidate.sig, lastSentSig) > CHANGED_RATIO) {
            lastSentSig = candidate.sig;
            captureForSend(candidate.img);
            wait = 'короткая реплика в очередь';
          }
          candidate = null;
        }
        const sentDiffNow = sigDiff(sig, lastSentSig);
        if (hasText && sentDiffNow > CHANGED_RATIO) {
          if (stable) {
            lastSentSig = sig;
            candidate = null;
            captureForSend(img);
            wait = 'новая реплика в очередь';
          } else {
            candidate = { sig, img };
          }
        } else if (heartbeat && !inFlight && !stripQueue.length) {
          lastSentSig = sig;
          captureForSend(img);
          wait = 'контрольная отправка';
        } else if (!hasText && sentDiffNow > CHANGED_RATIO) {
          lastSentSig = sig; // text disappeared: remember the empty strip, nothing to send
        }
      }
      statsEl.textContent =
        `Δкадр ${fmtNum(frameDiff)} (<${STABLE_RATIO}) · Δотпр ${fmtNum(sentDiff)} (>${CHANGED_RATIO}) · ` +
        `буквы ${(letterRatio * 100).toFixed(1)}% · полоса ${band.toFixed(2)} · ${textLike ? 'похоже на субтитры' : 'субтитров нет'} · ` +
        `запросов ${sentCount} · в очереди ${stripQueue.length} · ${wait}` + (lastStatus ? ` · ответ: ${lastStatus}` : '');
    }
  } catch (err) {
    console.error(err);
  }
  scheduleTick();
}
const fmtNum = (n) => (Number.isFinite(n) ? n.toFixed(2) : '-');

// Captured strips waiting for recognition (sent one by one, so lines keep their order
// and the server can tell repeats from new lines).
const stripQueue = [];
const MAX_STRIP_QUEUE = 4;

const snapCanvas = document.createElement('canvas');
function toJpeg(img) {
  if (!img) return new Promise((r) => stripCanvas.toBlob(r, 'image/jpeg', 0.85));
  snapCanvas.width = img.width;
  snapCanvas.height = img.height;
  snapCanvas.getContext('2d').putImageData(img, 0, 0);
  return new Promise((r) => snapCanvas.toBlob(r, 'image/jpeg', 0.85));
}

function captureForSend(img) {
  lastSendTime = Date.now();
  const blob = toJpeg(img); // snapshot of exactly this frame
  stripQueue.push({ blob, t: Date.now() });
  while (stripQueue.length > MAX_STRIP_QUEUE) stripQueue.shift();
  pumpStrips();
}

// Up to MAX_PARALLEL strips are recognized at once; results are still handled in capture order.
const MAX_PARALLEL = 2;
let inFlightCount = 0, seqNext = 0, seqDone = 0;
const results = new Map();

function pumpStrips() {
  while (inFlightCount < MAX_PARALLEL && stripQueue.length) {
    const item = stripQueue.shift();
    recognize(item, seqNext++);
  }
  inFlight = inFlightCount > 0;
}

async function recognize(item, seq) {
  inFlightCount++;
  inFlight = true;
  sentCount++;
  try {
    const form = new FormData();
    form.append('image', await item.blob, 'strip.jpg');
    form.append('recent', JSON.stringify(recentList()));
    for (const role of Object.keys(ROLES)) form.append('voice_' + role, S.voices[role] || 'device');
    // When lines pile up, ask for faster speech so the voice catches up with the game.
    form.append('rate', rateParam(catchUpPercent()));
    results.set(seq, { data: await api('api/frame', form), t: item.t });
  } catch (err) {
    results.set(seq, { error: err });
  } finally {
    inFlightCount--;
    flushResults();
    pumpStrips();
  }
}

function flushResults() {
  while (results.has(seqDone)) {
    const r = results.get(seqDone);
    results.delete(seqDone);
    seqDone++;
    if (r.error) addLog({ error: r.error.message });
    else handleResult(r.data, r.t);
  }
}

// Manual "recognize now" button.
function sendStrip() {
  captureForSend();
}

function handleResult(data, seenAt = Date.now()) {
  lastStatus = { empty: 'субтитров не видно', same: 'та же реплика', new: 'новая реплика' }[data.status] || data.status;
  if (data.status === 'empty') {
    addLog({ note: `распознавание: субтитров не видно (${data.ocr_ms} мс)` });
    return;
  }
  if (data.status !== 'new') {
    rememberTexts(data.texts); // still on screen: keep it fresh in the "already voiced" list
    return;
  }
  // Several lines can be on screen at once (e.g. Arthur and Susan): voice them top to bottom.
  const lines = data.lines || (data.text ? [data] : []);
  lines.forEach((ln, i) => {
    if (recentList().some((old) => sameLine(old, ln.text))) return; // already voiced by a parallel request
    rememberTexts([ln.text]);
    addLog({ ...ln, ocr_ms: data.ocr_ms, total_ms: i === 0 ? data.total_ms : undefined });
    if (ln.audio) enqueueAudio(ln.audio, seenAt, ln.text);
    else enqueueSpeech(ln.text, ln.role, seenAt);
  });
  rememberTexts(data.texts); // everything visible now counts as voiced
}

function addLog({ speaker, role, text, error, note, ocr_ms, total_ms }) {
  const li = document.createElement('li');
  if (note) {
    li.className = 'note';
    li.textContent = note;
  } else if (error) {
    li.innerHTML = `<span class="error"></span>`;
    li.firstChild.textContent = 'Ошибка: ' + error;
  } else {
    if (speaker || role) {
      const sp = document.createElement('span');
      sp.className = 'speaker';
      sp.textContent = (speaker || `(${ROLES[role] || role})`) + ': ';
      li.append(sp);
    }
    li.append(document.createTextNode(text));
    if (total_ms) {
      const meta = document.createElement('span');
      meta.className = 'meta';
      meta.textContent = `${ocr_ms} / ${total_ms} мс`;
      li.append(meta);
    }
  }
  logEl.prepend(li);
  while (logEl.children.length > 50) logEl.lastChild.remove();
}

// ---------- audio ----------
function ensureAudio() {
  // Must be called from a user gesture (iOS unlocks audio only on tap).
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    gainNode = audioCtx.createGain();
    gainNode.gain.value = S.volume / 100;
    gainNode.connect(audioCtx.destination);
  }
  if (audioCtx.state === 'suspended') audioCtx.resume();
  // iOS also unlocks speech synthesis only from a tap: speak a silent utterance once.
  if ('speechSynthesis' in window && !speechUnlocked) {
    const u = new SpeechSynthesisUtterance(' ');
    u.volume = 0;
    speechSynthesis.speak(u);
    speechUnlocked = true;
  }
}
let speechUnlocked = false;

// Queue items: { audio: ArrayBuffer } (server voice) or { text: string } (phone voice).
// A line is dropped only if it waited too long (the game has moved on), not just because
// another line arrived: that used to swallow phrases during fast dialogue.
const MAX_AUDIO_QUEUE = 8;
const STALE_MS = 30000;

function enqueue(item) {
  audioQueue.push(item);
  while (audioQueue.length > MAX_AUDIO_QUEUE) {
    const dropped = audioQueue.shift();
    addLog({ note: `пропущено (слишком много реплик подряд): ${dropped.label || ''}` });
  }
  if (!playing) playNext();
}
function enqueueAudio(b64, t = Date.now(), label = '') {
  if (!audioCtx || !b64) return;
  enqueue({ audio: Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer, t, label });
}
function enqueueSpeech(text, role = 'male', t = Date.now()) {
  if (!('speechSynthesis' in window)) {
    addLog({ error: 'браузер не умеет синтез речи' });
    return;
  }
  enqueue({ text, role, t, label: text });
}

async function playNext() {
  let item = audioQueue.shift();
  while (item && Date.now() - item.t > STALE_MS) {
    addLog({ note: `пропущено (устарело): ${item.label || ''}` });
    item = audioQueue.shift();
  }
  if (!item) { playing = false; return; }
  playing = true;
  try {
    if (item.text) {
      speakOnDevice(item.text, item.role, playNext);
      return;
    }
    const audio = await audioCtx.decodeAudioData(item.audio);
    const src = audioCtx.createBufferSource();
    src.buffer = audio;
    // Several lines still waiting: play a bit faster (slightly higher pitch) to catch up.
    if (audioQueue.length >= 2) src.playbackRate.value = 1.12;
    src.connect(gainNode);
    src.onended = playNext;
    src.start();
  } catch (err) {
    addLog({ error: 'аудио: ' + err.message });
    playNext();
  }
}

function speakOnDevice(text, role, done) {
  const u = new SpeechSynthesisUtterance(text);
  const voice = russianVoices().find((v) => v.name === S.deviceVoice) || russianVoices()[0];
  if (voice) u.voice = voice;
  u.lang = voice?.lang || 'ru-RU';
  u.rate = Math.min(2, Math.max(0.5, 1 + (S.rate + catchUpPercent()) / 100));
  // The pitch slider deepens male roles; women keep the natural pitch.
  u.pitch = role === 'female' ? 1 : Math.min(2, Math.max(0, S.pitch / 100));
  u.volume = Math.min(1, S.volume / 100);
  let finished = false;
  const finish = () => { if (!finished) { finished = true; done(); } };
  u.onend = finish;
  u.onerror = finish;
  // Safari sometimes never fires onend: don't let the queue hang forever.
  setTimeout(finish, 1000 + text.length * 150);
  speechSynthesis.speak(u);
}

// ▶ next to each role: say a sample line with that role's voice.
for (const btn of document.querySelectorAll('button.play')) {
  btn.addEventListener('click', async () => {
    ensureAudio();
    const role = btn.dataset.role;
    const voice = S.voices[role] || 'device';
    const text = TEST_LINES[role];
    if (voice === 'device') {
      enqueueSpeech(text, role);
      return;
    }
    const form = new FormData();
    form.append('text', text);
    form.append('voice', voice);
    form.append('rate', rateParam());
    try {
      enqueueAudio((await api('api/tts', form)).audio);
    } catch (err) {
      addLog({ error: err.message });
    }
  });
}

// ---------- wake lock ----------
async function requestWakeLock() {
  try {
    if ('wakeLock' in navigator) wakeLock = await navigator.wakeLock.request('screen');
  } catch { /* not critical */ }
}
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && running) requestWakeLock();
});

// ---------- start / stop ----------
btnCamera.addEventListener('click', () => { ensureAudio(); startCamera(); });

// Sends the current strip right away, bypassing the change detector (for debugging).
$('btnNow').addEventListener('click', () => {
  ensureAudio();
  if (!stream) return;
  recentTexts = [];
  addLog({ note: 'отправляю полосу вручную…' });
  sendStrip();
});

btnStart.addEventListener('click', () => {
  ensureAudio();
  running = !running;
  if (running) {
    lastSentSig = null;
    recentTexts = [];
    requestWakeLock();
    btnStart.textContent = 'Стоп';
    setStatus('озвучиваю', 'running');
  } else {
    wakeLock?.release().catch(() => {});
    wakeLock = null;
    btnStart.textContent = 'Старт';
    setStatus('пауза');
  }
  scheduleTick();
});

drawOverlay();
loadServerVoices();
