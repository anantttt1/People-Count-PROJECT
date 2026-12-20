// Smart Vision AI - People Counter. Everything runs in this page: camera -> AI (worker) -> tracker -> count.
// Nothing is sent anywhere and nothing is stored, apart from four display preferences kept in this browser.

import { DEFAULTS, MODELS, INPUT_SIZE, MIN_BOX_HEIGHT_FRAC, SLOW_MS, FAST_DEVICE_MS, FAST_TO_ACCURATE_MS } from './config.js';
import { isPhoneLike, pickStartMode, readDevice } from './device.js';
import { Preprocessor, parseDetections } from './detector.js';
import { Tracker } from './tracker.js';
import { Engine } from './engine.js';
import { Camera, describeCameraError } from './camera.js';
import { Overlay } from './overlay.js';
import { initPwa } from './pwa.js';

const $ = (id) => document.getElementById(id);
const el = {
  video: $('video'), overlay: $('overlay'), stage: $('stage'),
  chip: $('chip'), chipNum: $('chip-num'),
  veil: $('veil'), veilIcon: $('veil-icon'), veilTitle: $('veil-title'), veilText: $('veil-text'), veilBtn: $('veil-btn'),
  loadbar: $('loadbar'), loadbarText: $('loadbar-text'), loadbarFill: $('loadbar-fill'),
  slowHint: $('slow-hint'), slowFast: $('slow-fast'), hintText: $('hint-text'),
  count: $('count'), peak: $('peak'), peakReset: $('peak-reset'), speed: $('speed'),
  toggleCam: $('toggle-cam'), switchCam: $('switch-cam'), fullscreen: $('fullscreen'),
  quality: document.querySelectorAll('input[name="quality"]'),
  confidence: $('confidence'), confVal: $('conf-val'),
  showBoxes: $('show-boxes'), showScore: $('show-score'), mirror: $('mirror'),
  statusDot: $('status-dot'), statusText: $('status-text'),
  installBtn: $('install-btn'), installHelp: $('install-help'),
};

// ---------- settings (display preferences only, kept on this device) ----------
const PREF_KEY = 'sv-people-counter-prefs';
const settings = { ...DEFAULTS };
try {
  Object.assign(settings, JSON.parse(localStorage.getItem(PREF_KEY) || '{}'));
} catch { /* private mode or blocked storage: defaults are fine */ }
if (!MODELS[settings.quality]) settings.quality = DEFAULTS.quality;
// Only a mode the person picked themselves is remembered. Otherwise the device decides: Fast on phones and weak
// machines, Accurate elsewhere (and the app then adapts to the measured speed).
const DEVICE = readDevice();
if (!settings.qualityChosen) settings.quality = settings.slowDevice ? 'fast' : pickStartMode(DEVICE);   // slowDevice: measured slow in an earlier visit
settings.confidence = Math.min(0.7, Math.max(0.2, Number(settings.confidence) || DEFAULTS.confidence));
const savePrefs = () => {
  try { localStorage.setItem(PREF_KEY, JSON.stringify(settings)); } catch { /* ignore */ }
};

// ---------- state ----------
const engine = new Engine();
const tracker = new Tracker();
const pre = new Preprocessor(INPUT_SIZE);
const camera = new Camera(el.video);
const overlay = new Overlay(el.overlay);

const S = {
  cameraOn: false, modelReady: false, modelLoading: false, modelError: null, camError: null,
  tracks: [], updatedAt: 0, frameMs: 150, count: -1,
  videoW: 0, videoH: 0, mirror: true, userMirror: null,
  fps: 0, infMs: 0, samples: [], slowDismissed: false, hint: null, autoDowngraded: false, maxFailed: false,
};
let loopToken = 0;
let modelToken = 0;
let wake = null;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- UI helpers ----------
function setStatus(state, text) {
  el.statusDot.dataset.state = state;
  el.statusText.textContent = text;
}

function refreshStatus() {
  if (S.camError) return setStatus('error', 'Camera off');
  if (S.modelError) return setStatus('error', 'AI error');
  if (S.modelLoading) return setStatus('busy', 'Loading AI…');
  if (!S.cameraOn) return setStatus('idle', 'Camera off');
  if (!S.modelReady) return setStatus('busy', 'Starting…');
  if (document.hidden) return setStatus('idle', 'Paused');
  return setStatus('live', S.fps ? `Live · ${S.fps.toFixed(1)} fps` : 'Live');
}

function showVeil(kind, title, text, button) {
  el.veil.hidden = false;
  el.veilIcon.dataset.kind = kind;
  el.veilTitle.textContent = title;
  el.veilText.textContent = text;
  el.veilBtn.hidden = !button;
  if (button) { el.veilBtn.textContent = button.label; el.veilBtn.onclick = button.onClick; }
}
const hideVeil = () => { el.veil.hidden = true; };

function setLoadbar(text, fraction) {
  el.loadbar.hidden = text === null;
  if (text === null) return;
  el.loadbarText.textContent = text;
  const fill = el.loadbarFill;
  if (fraction == null) { fill.classList.add('indeterminate'); fill.style.width = ''; }
  else { fill.classList.remove('indeterminate'); fill.style.width = `${Math.round(fraction * 100)}%`; }
}

function setCount(n) {
  if (n === S.count) return;
  S.count = n;
  for (const node of [el.count, el.chipNum]) {
    node.textContent = String(n);
    node.classList.remove('pulse');
    void node.offsetWidth;   // restart the animation
    node.classList.add('pulse');
  }
}

function applyMirror() {
  S.mirror = S.userMirror === null ? camera.shouldMirror : S.userMirror;
  el.video.classList.toggle('mirrored', S.mirror);
  el.mirror.checked = S.mirror;
}

function updateButtons() {
  el.toggleCam.textContent = S.cameraOn ? 'Stop camera' : 'Start camera';
}

// ---------- AI model ----------
async function loadModel() {
  const token = ++modelToken;
  const model = MODELS[settings.quality];
  S.modelReady = false; S.modelLoading = true; S.modelError = null;
  tracker.reset();
  refreshStatus();
  const mb = Math.round(model.bytes / 1e6);
  setLoadbar(`Loading ${model.label.toLowerCase()} AI (${mb} MB, first time only)`, 0);
  try {
    await engine.load(model, {
      onProgress: (p) => {
        if (token !== modelToken) return;
        setLoadbar(`Loading ${model.label.toLowerCase()} AI (${mb} MB, first time only)  ${Math.round(p * 100)}%`, p);
        if (p >= 1) setLoadbar('Starting the AI…', null);
      },
    });
    if (token !== modelToken) return;
    S.modelReady = true; S.modelLoading = false;
    S.samples = [];
    setLoadbar(null);
  } catch (err) {
    if (token !== modelToken || String(err.message) === 'superseded') return;
    S.modelLoading = false; S.modelError = err.message || String(err);
    setLoadbar(null);
    if (settings.quality === 'max') {
      // The biggest model can run out of memory on phones: fall back to Accurate instead of showing an error.
      S.modelError = null;
      settings.quality = 'accurate'; settings.qualityChosen = false; S.maxFailed = true;
      el.quality.forEach((r) => { r.checked = r.value === 'accurate'; });
      savePrefs();
      loadModel();
      setHint('Max mode could not start on this device, so Accurate mode is used instead.', null, null, 'note');
      return;
    }
    showVeil('error', 'The AI could not start', S.modelError, { label: 'Try again', onClick: () => { S.modelError = null; if (S.cameraOn) hideVeil(); loadModel(); } });
  }
  refreshStatus();
}

// ---------- camera ----------
async function startCamera(opts) {
  S.cameraOn = false; S.camError = null;
  showVeil('busy', 'Starting camera…', 'Allow camera access when your browser asks. Video stays on this device.');
  refreshStatus();
  updateButtons();
  try {
    const info = opts && opts.switching ? await camera.next() : await camera.start(opts);
    if (!info) { S.cameraOn = !!camera.stream; hideVeil(); return; }
    S.cameraOn = true;
    S.videoW = info.width; S.videoH = info.height;
    el.stage.style.setProperty('--ar', String(info.width / info.height));
    overlay.resize();
    applyMirror();
    el.switchCam.hidden = info.deviceCount < 2;
    tracker.reset();
    hideVeil();
    if (S.modelError) showVeil('error', 'The AI could not start', S.modelError, { label: 'Try again', onClick: () => { S.modelError = null; hideVeil(); loadModel(); } });
    requestWakeLock();
    startLoop();
  } catch (err) {
    const d = describeCameraError(err);
    S.camError = d.code;
    showVeil('error', d.title, d.hint, { label: 'Try again', onClick: () => startCamera() });
  }
  updateButtons();
  refreshStatus();
}

function stopCamera() {
  loopToken++;
  camera.stop();
  S.cameraOn = false; S.tracks = []; S.camError = null;
  tracker.reset();
  setCount(0);
  el.peak.textContent = '0';
  el.speed.textContent = '–';
  overlay.clear();
  releaseWakeLock();
  showVeil('off', 'Camera is off', 'Press Start camera to count people again.', { label: 'Start camera', onClick: () => startCamera() });
  updateButtons();
  refreshStatus();
}

camera.onended = () => {
  loopToken++;
  S.cameraOn = false; S.camError = 'lost';
  setCount(0);
  overlay.clear();
  showVeil('error', 'Camera disconnected', 'The camera stopped sending video. Reconnect it, then press Try again.', { label: 'Try again', onClick: () => startCamera() });
  updateButtons();
  refreshStatus();
};

async function requestWakeLock() {
  try {
    if ('wakeLock' in navigator && !wake) {
      wake = await navigator.wakeLock.request('screen');
      wake.addEventListener('release', () => { wake = null; });
    }
  } catch { /* not supported or refused: the screen may dim, nothing else */ }
}
function releaseWakeLock() {
  if (wake) { wake.release().catch(() => {}); wake = null; }
}

// ---------- the counting loop ----------
function startLoop() {
  const token = ++loopToken;
  runLoop(token);
}

async function runLoop(token) {
  let failures = 0;
  while (token === loopToken) {
    const v = el.video;
    if (!S.cameraOn || !S.modelReady || document.hidden || v.readyState < 2 || !v.videoWidth) {
      await sleep(120);
      continue;
    }
    const t0 = performance.now();
    try {
      const input = engine.takeBuffer();
      const lb = pre.run(v, v.videoWidth, v.videoHeight, input);
      const res = await engine.infer(input);
      if (token !== loopToken) break;
      const dets = parseDetections(res.data, res.dims, lb, { minScore: tracker.opts.lowScore, minHeightFrac: MIN_BOX_HEIGHT_FRAC });
      const out = tracker.update(dets, performance.now());
      failures = 0;
      onResult(out, res.ms, v.videoWidth, v.videoHeight);
    } catch (err) {
      if (token !== loopToken || String(err.message) === 'superseded') break;
      if (++failures >= 3) {
        S.modelError = err.message || String(err);
        showVeil('error', 'The AI stopped', S.modelError, { label: 'Restart AI', onClick: () => { S.modelError = null; hideVeil(); loadModel(); startLoop(); } });
        refreshStatus();
        break;
      }
    }
    // Keep the CPU from running flat out: at most ~15 results per second.
    const spent = performance.now() - t0;
    if (spent < 66) await sleep(66 - spent);
  }
}

function onResult(out, inferMs, vw, vh) {
  S.tracks = out.tracks; S.updatedAt = performance.now(); S.frameMs = out.frameMs;
  S.videoW = vw; S.videoH = vh;
  S.fps = 1000 / Math.max(1, out.frameMs);
  S.infMs = inferMs;
  setCount(out.count);
  el.peak.textContent = String(out.peak);
  el.speed.textContent = `${S.fps.toFixed(1)} fps · ${Math.round(inferMs)} ms`;
  refreshStatus();

  // Adapt to this device: lighter mode when it is slow, a more accurate one when it has speed to spare.
  S.samples.push(inferMs);
  if (S.samples.length > 8) S.samples.shift();
  if (!S.slowDismissed && S.samples.length >= 6) {
    const sorted = [...S.samples].sort((a, b) => a - b);
    const med = sorted[sorted.length >> 1];
    const q = settings.quality;
    const auto = !settings.qualityChosen;   // the person has not picked a mode themselves
    const phone = isPhoneLike(DEVICE);
    if (q === 'accurate' && med > SLOW_MS.accurate) {
      if (auto) {
        S.autoDowngraded = true;
        switchQuality('fast', false);
        settings.slowDevice = true; savePrefs();
        setHint('This device is slow, so Fast mode was switched on to keep counting smooth.', 'Back to Accurate', 'accurate', 'note');
      } else setHint('This device runs the accurate AI slowly.', 'Switch to Fast mode', 'fast');
    } else if (q === 'max' && med > SLOW_MS.max) setHint('This device runs Max mode slowly.', 'Switch to Accurate', 'accurate');
    else if (q === 'fast' && auto && !S.autoDowngraded && med < FAST_TO_ACCURATE_MS) setHint('This device runs the Fast AI smoothly. Accurate mode finds more people correctly.', 'Switch to Accurate', 'accurate');
    else if (q === 'accurate' && !phone && !S.maxFailed && med < FAST_DEVICE_MS) setHint('This device is fast. Max mode finds even more people correctly.', 'Try Max mode (82 MB download)', 'max');
    else if (S.hint && S.hint.kind === 'suggest') setHint(null);
  }
}

/** The line under the video: a suggestion with a button (`to` = the mode it switches to) or a plain note. */
function setHint(text, label = null, to = null, kind = 'suggest') {
  S.hint = text ? { text, label, to, kind } : null;
  el.slowHint.hidden = !text;
  el.hintText.textContent = text || '';
  el.slowFast.hidden = !label;
  el.slowFast.textContent = label || '';
}

/** Changes the quality mode (and loads its model). */
function switchQuality(q, chosen = true) {
  if (!MODELS[q] || settings.quality === q) return;
  settings.quality = q; settings.qualityChosen = chosen; if (chosen) settings.slowDevice = false; S.slowDismissed = false;
  setHint(null);
  el.quality.forEach((r) => { r.checked = r.value === q; });
  savePrefs();
  loadModel();
}

// ---------- overlay drawing (every screen frame) ----------
function frame() {
  if (S.cameraOn && settings.boxes) {
    overlay.draw({
      tracks: S.tracks, videoW: S.videoW, videoH: S.videoH, mirror: S.mirror,
      showScore: !!settings.showScore, now: performance.now(), updatedAt: S.updatedAt, frameMs: S.frameMs,
    });
  } else {
    overlay.clear();
  }
  requestAnimationFrame(frame);
}

// ---------- wiring ----------
function bindUI() {
  el.toggleCam.addEventListener('click', () => (S.cameraOn ? stopCamera() : startCamera()));
  el.switchCam.addEventListener('click', () => startCamera({ switching: true }));
  el.peakReset.addEventListener('click', () => { tracker.peak = tracker.tracks.filter((t) => tracker.isVisible(t)).length; el.peak.textContent = String(tracker.peak); });

  el.quality.forEach((r) => r.addEventListener('change', () => { if (r.checked) switchQuality(r.value); }));
  el.slowFast.addEventListener('click', () => { if (S.hint && S.hint.to) switchQuality(S.hint.to); });

  el.confidence.addEventListener('input', () => {
    settings.confidence = Number(el.confidence.value) / 100;
    el.confVal.textContent = `${el.confidence.value}%`;
    tracker.setConfidence(settings.confidence);
    savePrefs();
  });
  el.showBoxes.addEventListener('change', () => { settings.boxes = el.showBoxes.checked; savePrefs(); });
  el.showScore.addEventListener('change', () => { settings.showScore = el.showScore.checked; savePrefs(); });
  el.mirror.addEventListener('change', () => { S.userMirror = el.mirror.checked; applyMirror(); });

  const fsTarget = el.stage;
  const canFs = document.fullscreenEnabled || document.webkitFullscreenEnabled;
  if (!canFs) el.fullscreen.hidden = true;
  el.fullscreen.addEventListener('click', () => {
    if (document.fullscreenElement || document.webkitFullscreenElement) {
      (document.exitFullscreen || document.webkitExitFullscreen).call(document);
    } else {
      (fsTarget.requestFullscreen || fsTarget.webkitRequestFullscreen).call(fsTarget);
    }
  });
  document.addEventListener('fullscreenchange', () => overlay.resize());

  window.addEventListener('resize', () => overlay.resize());
  new ResizeObserver(() => overlay.resize()).observe(el.stage);

  document.addEventListener('visibilitychange', () => {
    refreshStatus();
    if (!document.hidden && S.cameraOn) requestWakeLock();
  });
  if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
    navigator.mediaDevices.addEventListener('devicechange', async () => {
      el.switchCam.hidden = (await camera.listDevices()).length < 2;
    });
  }
}

function applySettingsToUI() {
  el.quality.forEach((r) => { r.checked = r.value === settings.quality; });
  el.confidence.value = String(Math.round(settings.confidence * 100));
  el.confVal.textContent = `${el.confidence.value}%`;
  tracker.setConfidence(settings.confidence);
  el.showBoxes.checked = !!settings.boxes;
  el.showScore.checked = !!settings.showScore;
  el.mirror.checked = true;
  setCount(0);
}

function boot() {
  initPwa({ button: el.installBtn, dialog: el.installHelp });
  bindUI();
  applySettingsToUI();
  overlay.resize();
  requestAnimationFrame(frame);
  loadModel();        // start downloading the AI straight away, in parallel with the camera
  startCamera();      // the browser shows its own permission prompt
}

boot();
