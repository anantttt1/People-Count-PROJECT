// Live counter page: camera -> WebSocket -> AI result -> overlay, counters, feed and alerts.
//
// Every number on this page comes from the server's per-frame `result` messages or from the
// REST API (stored events). Nothing is simulated: if the camera, the server or the AI model is
// not available, the page says so and shows no counts.

import { api, ensureAuth, promptLogin, timeZone, wireLogout } from "./api.js";
import { Camera, FrameGrabber, cameraSupport, describeError } from "./camera.js";
import { crossingsChart, setCrossings } from "./charts.js";
import { Overlay } from "./overlay.js";
import { LiveSocket } from "./stream.js";
import { $, confirmDialog, debounce, el, fmtDuration, fmtHour, fmtTime, icon, setStatus, toast } from "./ui.js";

// ------------------------------------------------------------------ elements
const E = {
  stCamera: $("#st-camera"), stModel: $("#st-model"), stLink: $("#st-link"), stDb: $("#st-db"),
  name: $("#session-name"),
  start: $("#btn-start"), pause: $("#btn-pause"), stop: $("#btn-stop"), reset: $("#btn-reset"),
  meta: $("#session-meta"),
  stage: $("#stage"), frame: $("#frame"), video: $("#video"), overlay: $("#overlay"),
  empty: $("#stage-empty"), emptyTitle: $("#empty-title"), emptyText: $("#empty-text"), startEmpty: $("#btn-start-empty"),
  banner: $("#banner"), hint: $("#stage-hint"),
  cameraSelect: $("#camera-select"), switchCam: $("#btn-switch"), resSelect: $("#res-select"),
  tgBoxes: $("#tg-boxes"), tgHeatmap: $("#tg-heatmap"), swap: $("#btn-swap"), openSettings: $("#btn-settings"),
  rFps: $("#r-fps"), rCamFps: $("#r-camfps"), rInf: $("#r-inf"), rRes: $("#r-res"), rModel: $("#r-model"),
  hourlyCanvas: $("#hourly-chart"), hourlyEmpty: $("#hourly-empty"),
  occupancy: $("#occupancy"), occ: $("#occ"), meter: $("#meter"), meterCaption: $("#meter-caption"),
  sIn: $("#s-in"), sOut: $("#s-out"), sLive: $("#s-live"), sMax: $("#s-max"),
  densityLevel: $("#density-level"), densityCov: $("#density-cov"),
  feed: $("#feed"), feedEmpty: $("#feed-empty"),
  sheet: $("#settings"), form: $("#settings-form"), formError: $("#settings-error"), saveDefault: $("#set-save"),
};

const MIN_FRAME_INTERVAL_MS = 1000 / 30; // never send faster than a 30 fps camera produces frames
const RESULT_TIMEOUT_MS = 15000;
const FEED_MAX = 60;
const BASE_TITLE = document.title;

// ------------------------------------------------------------------ state
const S = {
  defaults: null,        // admin defaults (GET /api/settings)
  settings: null,        // settings the next/current session uses
  session: null,         // {id, name, started_at, settings} while a session is live
  running: false,
  paused: false,
  starting: false,
  stopping: false,
  wantRunning: false,    // the user wants a session; used to reconnect after a dropped link
  reconnecting: false,
  reconnectTimer: null,
  reconnectAttempts: 0,
  inflight: false,
  lastSendAt: 0,
  watchdog: null,
  frameErrors: 0,
  pendingReplies: 0,     // > 0 while a caller awaits a specific server reply (it reports errors itself)
  counts: null,
  limits: null,
  detector: null,
  hourly: null,
  devices: [],
  banner: null,          // kind of the banner on screen ("capacity", "slow", "link", ...)
  lastSummary: null,
  hintShown: false,
  camFpsGen: 0,
};

const camera = new Camera(E.video);
const grabber = new FrameGrabber(640, 0.72);
const socket = new LiveSocket();
const overlay = new Overlay(E.overlay, { onLineChange: onLineEdited });
let hourlyChart = null;
let audioCtx = null;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clone = (o) => (o == null ? o : JSON.parse(JSON.stringify(o)));

// ------------------------------------------------------------------ boot
init();

async function init() {
  wireLogout();
  bindUi();
  bindSocket();
  try {
    hourlyChart = window.Chart ? crossingsChart(E.hourlyCanvas) : null;
  } catch {
    hourlyChart = null;
  }
  if (!hourlyChart) {
    E.hourlyEmpty.textContent = "The chart library didn't load. Reload the page.";
    E.hourlyEmpty.hidden = false;
  }
  new ResizeObserver(layoutStage).observe(E.stage);
  E.video.addEventListener("resize", layoutStage);
  requestAnimationFrame(renderLoop);
  setInterval(updateMeta, 1000);

  const unsupported = cameraSupport();
  if (unsupported) {
    setStatus(E.stCamera, "error", unsupported.name === "InsecureContext" ? "Needs HTTPS" : "Unsupported");
    showStageMessage(unsupported.title, unsupported.help, "error", null);
    E.start.disabled = true;
  }

  try {
    await ensureAuth();
  } catch (err) {
    setStatus(E.stLink, "error", "Unreachable");
    setStatus(E.stModel, "error", "Unknown");
    setStatus(E.stDb, "error", "Unknown");
    showBanner("link", err.message || "The server can't be reached.", "error");
    return;
  }
  document.addEventListener("auth-required", () => promptLogin().then(refreshData));
  await refreshData();
  scheduleHealth();
  setInterval(loadHourly, 60_000);
  updateButtons();
}

async function refreshData() {
  await Promise.allSettled([loadDefaults(), refreshHealth(), loadRecent(), loadHourly()]);
}

// ------------------------------------------------------------------ server status
let healthTimer = null;
function scheduleHealth() {
  clearTimeout(healthTimer);
  const loading = !S.detector || S.detector.status === "loading";
  healthTimer = setTimeout(async () => {
    await refreshHealth();
    scheduleHealth();
  }, loading ? 3000 : 30000);
}

async function refreshHealth() {
  try {
    const h = await api("/api/health");
    applyDetector(h.details?.detector || { status: h.detector });
    const ok = h.storage === "ok";
    const backend = h.details?.storage?.backend;
    setStatus(E.stDb, ok ? "ok" : "error", ok ? (backend === "supabase" ? "Supabase" : backend === "sqlite" ? "Local" : "OK") : "Error");
    E.stDb.title = ok ? "Analytics are being saved" : "The database is unavailable. Live counting continues and writes are retried.";
  } catch {
    setStatus(E.stModel, "error", "Unknown");
    setStatus(E.stDb, "error", "Unknown");
  }
}

function applyDetector(info) {
  if (!info) return;
  S.detector = { ...(S.detector || {}), ...info };
  const d = S.detector;
  const tones = { ready: ["ok", "Ready"], degraded: ["warn", "Fallback"], loading: ["busy", "Loading"], failed: ["error", "Failed"] };
  const [tone, label] = tones[d.status] || ["idle", d.status || "Unknown"];
  setStatus(E.stModel, tone, label);
  E.stModel.title = d.message || (d.model ? `${d.model}${d.device ? " on " + d.device : ""}` : "");
  if (d.model) E.rModel.textContent = d.device ? `${d.model} · ${d.device}` : d.model;
  if (d.status === "failed") {
    showBanner("model", `The AI model could not be loaded: ${d.message || "unknown error"}. Counting is unavailable until this is fixed (see the server log).`, "error");
  } else if (S.banner === "model") {
    hideBanner("model");
  }
}

// ------------------------------------------------------------------ settings
async function loadDefaults() {
  try {
    S.defaults = await api("/api/settings");
    if (!S.running && !S.settings) {
      S.settings = clone(S.defaults);
      applySettingsToOverlay();
    }
  } catch {
    /* the WebSocket "ready" message also carries the defaults */
  }
}

function applySettingsToOverlay() {
  const s = S.settings;
  if (!s) return;
  overlay.line = { ...s.line };
  overlay.invert = !!s.invert_direction;
  overlay.showConfidence = !!s.show_confidence;
  overlay.render();
}

// ------------------------------------------------------------------ UI wiring
function bindUi() {
  E.start.addEventListener("click", start);
  E.startEmpty.addEventListener("click", start);
  E.stop.addEventListener("click", () => stop());
  E.pause.addEventListener("click", togglePause);
  E.reset.addEventListener("click", reset);
  E.switchCam.addEventListener("click", cycleCamera);
  E.cameraSelect.addEventListener("change", () => camera.active && restartCamera());
  E.resSelect.addEventListener("change", () => camera.active && restartCamera());

  E.tgBoxes.addEventListener("click", () => {
    overlay.showBoxes = !overlay.showBoxes;
    E.tgBoxes.setAttribute("aria-pressed", String(overlay.showBoxes));
  });
  E.tgHeatmap.addEventListener("click", () => {
    overlay.showHeatmap = !overlay.showHeatmap;
    E.tgHeatmap.setAttribute("aria-pressed", String(overlay.showHeatmap));
    if (overlay.showHeatmap && !overlay.heatmap) toast("The heatmap fills in as people are detected.", "info");
  });
  E.swap.addEventListener("click", () => {
    if (!S.settings) return;
    S.settings.invert_direction = !S.settings.invert_direction;
    applySettingsToOverlay();
    sendConfig();
    toast(`Entry is now the ${S.settings.invert_direction ? "other" : "original"} direction. Follow the “In” arrow.`, "info");
  });

  // keyboard alternative to dragging the line
  E.overlay.setAttribute("tabindex", "0");
  E.overlay.addEventListener("keydown", onOverlayKey);

  E.openSettings.addEventListener("click", openSettings);
  E.sheet.querySelector("[data-close]").addEventListener("click", () => E.sheet.close());
  E.form.addEventListener("input", onSettingsInput);
  E.form.addEventListener("submit", async (e) => {
    e.preventDefault();
    await submitSettings(false);
  });
  E.saveDefault.addEventListener("click", () => submitSettings(true));

  if (navigator.mediaDevices?.addEventListener) {
    navigator.mediaDevices.addEventListener("devicechange", () => camera.active && refreshDeviceList());
  }
  camera.onEnded = onCameraLost;

  window.addEventListener("beforeunload", (e) => {
    if (!S.running) return; // ask before closing the tab mid-session
    e.preventDefault();
    e.returnValue = "";
  });
}

function updateButtons() {
  const busy = S.starting || S.stopping;
  const blocked = !!cameraSupport();
  E.start.disabled = blocked || busy || S.running || S.reconnecting;
  E.start.textContent = S.starting ? "Starting…" : "Start counting";
  E.startEmpty.disabled = E.start.disabled;
  E.pause.disabled = !S.running || busy;
  E.pause.textContent = S.paused ? "Resume" : "Pause";
  E.stop.disabled = !(S.running || S.reconnecting) || S.stopping;
  E.reset.disabled = !S.running || busy;
  E.switchCam.disabled = !camera.active || busy;
  E.name.disabled = S.running || busy || S.reconnecting;
}

// ------------------------------------------------------------------ start / stop
async function start() {
  if (S.starting || S.running) return;
  S.starting = true;
  S.wantRunning = true;
  updateButtons();
  unlockAudio(); // created inside the click so alerts can play later
  try {
    if (!camera.active) await startCamera();
    await connectSocket();
    await startSession();
  } catch (err) {
    S.wantRunning = false;
    reportStartError(err);
  } finally {
    S.starting = false;
    updateButtons();
  }
}

function reportStartError(err) {
  if (err.title) {
    // camera problem
    camera.stop();
    showStageMessage(err.title, err.help, "error", "Try again");
    return;
  }
  camera.stop();
  socket.close();
  hideBanner("model-wait");
  setStatus(E.stCamera, "idle", "Off");
  setStatus(E.stLink, "idle", "Not connected");
  const messages = {
    detector_loading: "The AI model is still loading. Wait a few seconds and press Start again.",
    detector_failed: `The AI model is not available: ${err.message}`,
    too_many_sessions: err.message,
  };
  showStageMessage("Counting didn't start", messages[err.code] || err.message || "Unknown error.", "error", "Try again");
}

async function startCamera() {
  setStatus(E.stCamera, "busy", "Waiting for permission");
  E.emptyTitle.textContent = "Allow the camera";
  E.emptyText.textContent = "Your browser is asking for camera permission. Choose Allow to start counting.";
  E.empty.dataset.tone = "";
  try {
    const info = await camera.start(E.cameraSelect.value, E.resSelect.value);
    onCameraStarted(info);
  } catch (err) {
    const e = describeError(err);
    setStatus(E.stCamera, "error", e.name === "NotAllowedError" || e.name === "PermissionDeniedError" ? "Blocked" : "Error");
    throw e;
  }
}

function onCameraStarted(info) {
  E.empty.hidden = true;
  E.frame.hidden = false;
  layoutStage();
  setStatus(E.stCamera, S.paused ? "warn" : "ok", S.paused ? "Paused" : "On");
  E.stCamera.title = info.label || "";
  E.rRes.textContent = `${E.video.videoWidth} × ${E.video.videoHeight}`;
  refreshDeviceList();
  measureCameraFps();
  if (!S.hintShown) {
    S.hintShown = true;
    E.hint.hidden = false;
    setTimeout(() => (E.hint.hidden = true), 7000);
  }
  updateButtons();
}

async function connectSocket(retryAuth = true) {
  if (socket.open) return;
  setStatus(E.stLink, "busy", "Connecting");
  try {
    const ready = await socket.connect();
    S.limits = ready.limits;
    applyDetector(ready.detector);
    if (!S.defaults) S.defaults = ready.defaults;
    if (!S.settings) {
      S.settings = clone(ready.defaults);
      applySettingsToOverlay();
    }
    setStatus(E.stLink, "ok", "Connected");
  } catch (err) {
    setStatus(E.stLink, "error", "Not connected");
    if (retryAuth && (err.code === "auth_required" || err.code === 4401)) {
      await promptLogin();
      return connectSocket(false);
    }
    throw new Error(err.message || "Connection to the server failed.");
  }
}

/** Wait for the next server message of one of `types` (or a dropped connection). */
function nextMessage(types, timeoutMs = 10000) {
  S.pendingReplies++;
  return new Promise((resolve, reject) => {
    const handlers = {};
    const done = () => {
      clearTimeout(timer);
      for (const [t, h] of Object.entries(handlers)) socket.removeEventListener(t, h);
      S.pendingReplies--;
    };
    const timer = setTimeout(() => {
      done();
      reject(new Error("The server didn't answer in time."));
    }, timeoutMs);
    for (const t of types) {
      handlers[t] = (e) => {
        done();
        resolve(e.detail);
      };
      socket.addEventListener(t, handlers[t]);
    }
    handlers.close = () => {
      done();
      reject(new Error("The connection to the server was lost."));
    };
    socket.addEventListener("close", handlers.close);
  });
}

async function startSession() {
  for (let attempt = 0; ; attempt++) {
    const reply = nextMessage(["session", "error"]);
    socket.send({ type: "start", name: E.name.value.trim() || "Untitled session", settings: S.settings });
    const msg = await reply;
    if (msg.type === "session") return msg; // the global "session" handler already updated the page
    if (msg.code === "detector_loading" && attempt < 45) {
      showBanner("model-wait", "The AI model is still loading. Counting starts as soon as it is ready…", "info");
      await sleep(2000);
      continue;
    }
    throw Object.assign(new Error(msg.message), { code: msg.code });
  }
}

async function stop({ title, text, tone } = {}) {
  if (S.stopping) return;
  S.stopping = true;
  S.wantRunning = false;
  cancelReconnect();
  updateButtons();
  let counts = S.counts;
  if (S.running && socket.open) {
    try {
      const reply = nextMessage(["stopped"], 6000);
      socket.send({ type: "stop" });
      const msg = await reply;
      if (msg.counts) counts = msg.counts;
    } catch {
      /* the server also ends the session when the socket closes */
    }
  }
  const session = S.session;
  endLocalSession();
  camera.stop();
  socket.close();
  setStatus(E.stCamera, "idle", "Off");
  setStatus(E.stLink, "idle", "Not connected");
  E.rFps.textContent = E.rCamFps.textContent = E.rInf.textContent = E.rRes.textContent = "–";
  if (session && counts) {
    S.lastSummary = { name: session.name, counts, endedAt: Date.now() };
    pushFeed({ type: "info", ts: Date.now() / 1000, label: "Session saved", detail: `${session.name} · ${counts.entries} in, ${counts.exits} out` }, true);
  }
  const summary = counts && session
    ? `${session.name}: ${counts.entries} ${counts.entries === 1 ? "entry" : "entries"}, ${counts.exits} ${counts.exits === 1 ? "exit" : "exits"}, at most ${counts.max_occupancy} inside. It is saved in Analytics.`
    : "The camera is off.";
  showStageMessage(title || "Session ended", text || summary, tone || "", "Start a new session");
  S.stopping = false;
  updateButtons();
  setTimeout(loadHourly, 1500); // the write queue flushes in the background
}

function endLocalSession() {
  S.running = false;
  S.paused = false;
  S.session = null;
  S.inflight = false;
  clearTimeout(S.watchdog);
  overlay.clearTracks();
  clearCapacityAlert();
  hideBanner();
}

function showStageMessage(title, text, tone, buttonLabel) {
  E.frame.hidden = true;
  E.hint.hidden = true; // the drag hint belongs to the live view only
  E.empty.hidden = false;
  E.empty.dataset.tone = tone || "";
  E.emptyTitle.textContent = title;
  E.emptyText.textContent = text;
  E.startEmpty.hidden = !buttonLabel;
  if (buttonLabel) E.startEmpty.textContent = buttonLabel;
}

// ------------------------------------------------------------------ pause / reset
function togglePause() {
  if (!S.running) return;
  S.paused = !S.paused;
  socket.send({ type: S.paused ? "pause" : "resume" });
  if (S.paused) {
    E.video.pause();
    overlay.clearTracks();
    setStatus(E.stCamera, "warn", "Paused");
    showBanner("paused", "Counting is paused. The camera stays on until you press Stop.", "info");
  } else {
    E.video.play().catch(() => {});
    setStatus(E.stCamera, "ok", "On");
    hideBanner("paused");
    pump();
  }
  updateButtons();
}

async function reset() {
  if (!S.running) return;
  const ok = await confirmDialog({
    title: "Reset the counters?",
    body: "This ends the current session - its numbers stay in the history - and starts a new one at zero with the same name and settings.",
    confirm: "Reset counters",
    danger: true,
  });
  if (!ok || !S.running) return;
  try {
    const reply = nextMessage(["session", "error"]);
    socket.send({ type: "reset" });
    const msg = await reply;
    if (msg.type === "error") throw new Error(msg.message);
    toast("Counters reset. The previous session was saved.", "ok");
  } catch (err) {
    toast(`Reset failed: ${err.message}`, "error");
  }
}

// ------------------------------------------------------------------ socket events
function bindSocket() {
  socket.addEventListener("session", (e) => onSession(e.detail));
  socket.addEventListener("result", (e) => onResult(e.detail));
  socket.addEventListener("error", (e) => onServerError(e.detail));
  socket.addEventListener("config_applied", (e) => {
    S.settings = e.detail.settings;
    applySettingsToOverlay();
  });
  socket.addEventListener("close", onSocketClosed);
}

function onSession(msg) {
  const { session, counts } = msg;
  S.session = session;
  S.settings = session.settings;
  S.running = true;
  S.paused = false;
  S.inflight = false;
  S.frameErrors = 0;
  S.counts = null;
  overlay.clearTracks();
  overlay.heatmap = null;
  applySettingsToOverlay();
  clearCapacityAlert();
  hideBanner();
  renderCounts(counts, { max: session.settings.max_capacity, exceeded: false });
  renderDensity(null);
  setStatus(E.stLink, "ok", "Live");
  setStatus(E.stCamera, "ok", "On");
  pushFeed({ type: "info", ts: Date.parse(session.started_at) / 1000, label: "Counting started", detail: session.name }, true);
  updateButtons();
  pump();
}

function onServerError(msg) {
  switch (msg.code) {
    case "bad_frame":
    case "processing_failed":
      S.inflight = false;
      clearTimeout(S.watchdog);
      S.frameErrors++;
      if (S.frameErrors >= 3) showBanner("frames", `${msg.message} Retrying…`, "error");
      setTimeout(pump, Math.min(2000, 150 * S.frameErrors));
      return;
    case "paused":
    case "no_session":
      S.inflight = false;
      clearTimeout(S.watchdog);
      return;
    default:
      if (S.pendingReplies > 0 || S.starting) return; // the waiting caller shows it
      toast(msg.message || "The server reported an error.", "error", 7000);
  }
}

function onSocketClosed(e) {
  const code = e.detail?.code;
  S.inflight = false;
  clearTimeout(S.watchdog);
  if (S.stopping || !S.wantRunning || S.starting) return;
  // Unexpected drop while counting: the server has ended (and saved) the session.
  S.running = false;
  S.session = null;
  overlay.clearTracks();
  if (code === 4401) {
    setStatus(E.stLink, "error", "Signed out");
    promptLogin().then(() => S.wantRunning && reconnect());
    return;
  }
  setStatus(E.stLink, "warn", "Reconnecting");
  showBanner("link", "Lost the connection to the server. Reconnecting… Counts so far are saved.", "error");
  S.reconnecting = true;
  updateButtons();
  scheduleReconnect();
}

function scheduleReconnect() {
  clearTimeout(S.reconnectTimer);
  const delay = Math.min(30000, 1000 * 2 ** S.reconnectAttempts);
  S.reconnectAttempts++;
  S.reconnectTimer = setTimeout(reconnect, delay);
}

async function reconnect() {
  if (!S.wantRunning) return;
  try {
    if (!camera.active) await startCamera();
    await connectSocket();
    await startSession();
    S.reconnecting = false;
    S.reconnectAttempts = 0;
    hideBanner("link");
    toast("Reconnected. A new session started; the earlier counts are in the history.", "ok", 7000);
  } catch (err) {
    if (err.title) {
      // the camera itself failed: give up and explain
      S.reconnecting = false;
      S.wantRunning = false;
      reportStartError(err);
    } else {
      setStatus(E.stLink, "warn", "Reconnecting");
      scheduleReconnect();
    }
  }
  updateButtons();
}

function cancelReconnect() {
  clearTimeout(S.reconnectTimer);
  S.reconnecting = false;
  S.reconnectAttempts = 0;
}

// ------------------------------------------------------------------ frame loop (stop-and-wait)
async function pump() {
  if (!S.running || S.paused || S.inflight || !camera.active || !socket.open) return;
  const wait = MIN_FRAME_INTERVAL_MS - (performance.now() - S.lastSendAt);
  if (wait > 0) {
    S.inflight = true; // reserve the slot so only one timer is pending
    setTimeout(() => {
      S.inflight = false;
      pump();
    }, wait);
    return;
  }
  S.inflight = true;
  let blob;
  try {
    blob = await grabber.grab(E.video);
  } catch {
    blob = null;
  }
  if (!blob) {
    S.inflight = false;
    setTimeout(pump, 120); // video not ready yet (e.g. while switching cameras)
    return;
  }
  if (S.limits && blob.size > S.limits.max_frame_bytes) {
    grabber.quality = Math.max(0.4, grabber.quality - 0.1);
    S.inflight = false;
    setTimeout(pump, 0);
    return;
  }
  const buffer = await blob.arrayBuffer();
  if (!S.running || S.paused || !socket.open) {
    S.inflight = false;
    return;
  }
  socket.sendFrame(buffer);
  S.lastSendAt = performance.now();
  clearTimeout(S.watchdog);
  S.watchdog = setTimeout(() => {
    S.inflight = false;
    showBanner("slow", "The server is taking unusually long to analyse frames. Still trying…", "error");
    pump();
  }, RESULT_TIMEOUT_MS);
}

function onResult(msg) {
  S.inflight = false;
  clearTimeout(S.watchdog);
  S.frameErrors = 0;
  if (S.banner === "slow" || S.banner === "frames") hideBanner();
  if (!S.running) return;
  if (!S.paused) overlay.tracks = msg.tracks;
  if (msg.heatmap) overlay.heatmap = msg.heatmap;
  renderCounts(msg.counts, msg.capacity);
  renderDensity(msg.density);
  E.rFps.textContent = msg.perf.fps ? msg.perf.fps.toFixed(1) : "–";
  E.rInf.textContent = Math.round(msg.perf.inference_ms);
  for (const ev of msg.events) handleEvent(ev);
  Promise.resolve().then(pump);
}

function handleEvent(ev) {
  if (ev.type === "entry" || ev.type === "exit") {
    overlay.markCounted(ev.track_id, ev.type);
    pushFeed({ type: ev.type, ts: ev.ts, detail: `Person #${ev.track_id} · ${ev.occupancy} inside` }, true);
    bumpHourly(ev.type, ev.ts);
  } else if (ev.type === "capacity_exceeded") {
    showCapacityAlert(ev);
    pushFeed({ type: ev.type, ts: ev.ts, detail: `${ev.occupancy} inside, limit ${ev.capacity}` }, true);
  } else if (ev.type === "capacity_cleared") {
    clearCapacityAlert();
    pushFeed({ type: ev.type, ts: ev.ts, detail: `${ev.occupancy} inside, limit ${ev.capacity}` }, true);
  }
}

// ------------------------------------------------------------------ rendering
function renderCounts(c, capacity) {
  const prev = S.counts;
  S.counts = c;
  E.occ.textContent = c.occupancy;
  if (prev && prev.occupancy !== c.occupancy) {
    E.occ.classList.remove("bump");
    void E.occ.offsetWidth; // restart the animation
    E.occ.classList.add("bump");
  }
  E.sIn.textContent = c.entries;
  E.sOut.textContent = c.exits;
  E.sLive.textContent = c.live;
  E.sMax.textContent = c.max_occupancy;

  const cap = capacity?.max ?? null;
  const bar = E.meter.firstElementChild;
  if (!cap) {
    bar.style.width = "0%";
    E.meter.dataset.level = "";
    E.meterCaption.textContent = "Capacity limit not set";
  } else {
    const share = c.occupancy / cap;
    bar.style.width = `${Math.max(0, Math.min(1, share)) * 100}%`;
    E.meter.dataset.level = share > 1 ? "over" : share >= 0.8 ? "high" : "";
    E.meterCaption.textContent = `${c.occupancy} of ${cap} allowed (${Math.round(Math.max(0, share) * 100)}%)`;
  }
  if (c.occupancy < 0) {
    E.meterCaption.textContent = "More exits than entries so far: people were probably inside before counting started.";
  }
  E.occupancy.dataset.over = String(!!capacity?.exceeded);
}

function renderDensity(d) {
  if (!d) {
    E.densityLevel.textContent = "–";
    E.densityLevel.dataset.level = "";
    E.densityCov.textContent = "";
    return;
  }
  const names = { low: "Low", moderate: "Moderate", high: "High" };
  E.densityLevel.textContent = names[d.level] || d.level;
  E.densityLevel.dataset.level = d.level;
  E.densityCov.textContent = `${Math.round(d.coverage * 100)}% of view`;
  E.densityLevel.parentElement.title = "Share of the camera view covered by detected people (a heuristic, not people per m²).";
}

function renderLoop() {
  if (!E.frame.hidden) overlay.render();
  requestAnimationFrame(renderLoop);
}

/** Size the video + overlay to the camera's aspect ratio inside the stage (letterboxed). */
function layoutStage() {
  const vw = E.video.videoWidth;
  const vh = E.video.videoHeight;
  if (!vw || !vh) return;
  const small = window.matchMedia("(max-width: 680px)").matches;
  E.stage.style.aspectRatio = small ? `${vw} / ${vh}` : "";
  const W = E.stage.clientWidth;
  const H = E.stage.clientHeight;
  const scale = Math.min(W / vw, H / vh);
  const w = Math.max(1, Math.floor(vw * scale));
  const h = Math.max(1, Math.floor(vh * scale));
  E.frame.style.width = `${w}px`;
  E.frame.style.height = `${h}px`;
  overlay.setSize(w, h);
  overlay.render();
  E.rRes.textContent = `${vw} × ${vh}`;
}

function measureCameraFps() {
  const gen = ++S.camFpsGen;
  const video = E.video;
  if (!("requestVideoFrameCallback" in HTMLVideoElement.prototype)) {
    E.rCamFps.textContent = Math.round(camera.frameRate) || "–";
    return;
  }
  let frames = 0;
  let t0 = performance.now();
  const tick = (now) => {
    if (gen !== S.camFpsGen || !camera.active) return;
    frames++;
    if (now - t0 >= 1000) {
      E.rCamFps.textContent = Math.round((frames * 1000) / (now - t0));
      frames = 0;
      t0 = now;
    }
    video.requestVideoFrameCallback(tick);
  };
  video.requestVideoFrameCallback(tick);
}

function updateMeta() {
  if (S.reconnecting) {
    E.meta.textContent = "Reconnecting to the server…";
  } else if (S.running && S.session) {
    const started = Date.parse(S.session.started_at);
    E.meta.textContent = `${S.paused ? "Paused" : "Live"} · ${S.session.name} · ${fmtDuration(Date.now() - started)}`;
  } else if (S.lastSummary) {
    E.meta.textContent = `Last session ended ${fmtTime(S.lastSummary.endedAt)}`;
  } else {
    E.meta.textContent = "No session running";
  }
}

// ------------------------------------------------------------------ alerts + banners
function showBanner(kind, text, tone = "info") {
  if (S.banner === "capacity" && kind !== "capacity") {
    toast(text, tone === "error" ? "error" : "info", 6000); // never hide a capacity alert
    return;
  }
  S.banner = kind;
  E.banner.dataset.tone = tone;
  E.banner.replaceChildren(icon(tone === "info" ? "info" : "alert"), el("span", { text }));
  E.banner.hidden = false;
}

function hideBanner(kind) {
  if (kind && S.banner !== kind) return;
  S.banner = null;
  E.banner.hidden = true;
}

function showCapacityAlert(ev) {
  S.banner = "capacity";
  E.banner.dataset.tone = "alert";
  E.banner.replaceChildren(
    icon("alert"),
    el("span", {}, el("strong", { text: "Capacity exceeded. " }), `${ev.occupancy} people inside, the limit is ${ev.capacity}.`),
  );
  E.banner.hidden = false;
  document.title = `(!) Over capacity - ${BASE_TITLE}`;
  beep();
}

function clearCapacityAlert() {
  if (S.banner === "capacity") {
    S.banner = null;
    E.banner.hidden = true;
  }
  document.title = BASE_TITLE;
}

function unlockAudio() {
  try {
    audioCtx ||= new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume();
  } catch {
    audioCtx = null;
  }
}

function beep() {
  if (!audioCtx || !S.settings?.audio_alerts) return;
  const t0 = audioCtx.currentTime + 0.02;
  for (let i = 0; i < 3; i++) {
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    const t = t0 + i * 0.28;
    osc.type = "sine";
    osc.frequency.value = 880;
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.exponentialRampToValueAtTime(0.25, t + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.2);
    osc.connect(gain).connect(audioCtx.destination);
    osc.start(t);
    osc.stop(t + 0.22);
  }
}

// ------------------------------------------------------------------ activity feed
const FEED_LABELS = {
  entry: ["Entry", "entry"],
  exit: ["Exit", "exit"],
  capacity_exceeded: ["Capacity exceeded", "alert"],
  capacity_cleared: ["Back under capacity", "check"],
  info: ["", "info"],
};

function pushFeed(item, fresh) {
  const [label, glyph] = FEED_LABELS[item.type] || FEED_LABELS.info;
  const when = new Date(item.ts * 1000);
  const li = el(
    "li",
    { class: `${item.type}${fresh ? " fresh" : ""}` },
    el("span", { class: "glyph" }, icon(glyph)),
    el("span", { class: "what" }, item.label || label, item.detail ? el("small", { text: item.detail }) : null),
    el("time", { datetime: when.toISOString(), text: fmtTime(when) }),
  );
  E.feed.prepend(li);
  while (E.feed.children.length > FEED_MAX) E.feed.lastElementChild.remove();
  E.feedEmpty.hidden = true;
}

async function loadRecent() {
  try {
    const { events } = await api("/api/events/recent?limit=20");
    for (const ev of events.slice().reverse()) {
      pushFeed({
        type: ev.event_type,
        ts: Date.parse(ev.occurred_at) / 1000,
        detail: `${ev.session_name} · ${ev.occupancy_after} inside`,
      }, false);
    }
  } catch {
    /* the feed still shows live events */
  }
}

// ------------------------------------------------------------------ hourly chart
async function loadHourly() {
  if (!hourlyChart) return;
  try {
    S.hourly = await api(`/api/analytics/hourly?tz=${encodeURIComponent(timeZone())}`);
    drawHourly();
  } catch {
    /* keep the last chart */
  }
}

function drawHourly() {
  const hours = S.hourly.hours;
  setCrossings(hourlyChart, hours.map((h) => fmtHour(h.hour)), hours.map((h) => h.entries), hours.map((h) => h.exits));
  E.hourlyEmpty.hidden = hours.some((h) => h.traffic > 0);
}

/** Add a live crossing to today's chart right away; the next refresh replaces it with stored data. */
function bumpHourly(type, ts) {
  if (!S.hourly || !hourlyChart) return;
  const d = new Date(ts * 1000);
  const local = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  if (local !== S.hourly.date) {
    loadHourly();
    return;
  }
  const bucket = S.hourly.hours[d.getHours()];
  bucket[type === "entry" ? "entries" : "exits"] += 1;
  bucket.traffic += 1;
  drawHourly();
}

// ------------------------------------------------------------------ cameras
async function refreshDeviceList() {
  let devices = [];
  try {
    devices = await camera.listDevices();
  } catch {
    return;
  }
  S.devices = devices.filter((d) => d.deviceId);
  const sel = E.cameraSelect;
  const previous = sel.value;
  sel.querySelector("optgroup")?.remove();
  if (S.devices.length) {
    const group = el("optgroup", { label: "Cameras on this device" });
    S.devices.forEach((d, i) => group.append(el("option", { value: d.deviceId, text: d.label || `Camera ${i + 1}` })));
    sel.append(group);
  }
  const activeId = camera.stream?.getVideoTracks()[0]?.getSettings().deviceId;
  if (activeId && S.devices.some((d) => d.deviceId === activeId)) sel.value = activeId;
  else sel.value = previous;
}

function cycleCamera() {
  const sel = E.cameraSelect;
  if (S.devices.length > 1) {
    const activeId = camera.stream?.getVideoTracks()[0]?.getSettings().deviceId;
    const i = S.devices.findIndex((d) => d.deviceId === activeId);
    sel.value = S.devices[(i + 1) % S.devices.length].deviceId;
  } else {
    sel.value = sel.value === "facing:environment" ? "facing:user" : "facing:environment";
  }
  restartCamera();
}

async function restartCamera() {
  if (!camera.active) return;
  E.switchCam.disabled = true;
  overlay.clearTracks();
  try {
    onCameraStarted(await camera.start(E.cameraSelect.value, E.resSelect.value));
  } catch (err) {
    const e = describeError(err);
    if (e.name === "NotReadableError" || e.name === "AbortError") {
      // Some phones can't open a second camera while the first is still on.
      camera.stop();
      try {
        onCameraStarted(await camera.start(E.cameraSelect.value, E.resSelect.value));
      } catch (err2) {
        const e2 = describeError(err2);
        if (S.running) await stop({ title: e2.title, text: `${e2.help} The session was saved.`, tone: "error" });
        else showStageMessage(e2.title, e2.help, "error", "Try again");
        return;
      }
    } else {
      toast(`${e.title}. ${e.help}`, "error", 8000);
    }
  } finally {
    updateButtons();
  }
  pump();
}

function onCameraLost() {
  setStatus(E.stCamera, "error", "Disconnected");
  if (S.running || S.reconnecting) {
    stop({
      title: "Camera disconnected",
      text: "The camera stopped sending video (unplugged, used by another app, or permission withdrawn). The session was saved. Press Start to begin again.",
      tone: "error",
    });
  } else {
    camera.stop();
    showStageMessage("Camera disconnected", "Press Start to try again.", "error", "Try again");
    updateButtons();
  }
}

// ------------------------------------------------------------------ counting line
const sendConfig = debounce(() => {
  if (S.running && socket.open && S.settings) socket.send({ type: "config", settings: S.settings });
}, 150);

let lineTipShown = false;
function onLineEdited(line) {
  if (!S.settings) return;
  S.settings.line = line;
  sendConfig();
  if (!lineTipShown) {
    lineTipShown = true;
    toast("Line moved. To keep this position for new sessions, open Settings and choose Save as default.", "info", 6500);
  }
}

function onOverlayKey(e) {
  const keys = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] };
  const dir = keys[e.key];
  if (!dir || !S.settings) return;
  e.preventDefault();
  const step = e.shiftKey ? 0.05 : 0.01;
  const L = overlay.line;
  const dx = Math.max(-Math.min(L.x1, L.x2), Math.min(1 - Math.max(L.x1, L.x2), dir[0] * step));
  const dy = Math.max(-Math.min(L.y1, L.y2), Math.min(1 - Math.max(L.y1, L.y2), dir[1] * step));
  const r = (v) => Math.round(v * 1000) / 1000;
  overlay.line = { x1: r(L.x1 + dx), y1: r(L.y1 + dy), x2: r(L.x2 + dx), y2: r(L.y2 + dy) };
  overlay.render();
  onLineEdited({ ...overlay.line });
}

// ------------------------------------------------------------------ settings sheet
const RANGES = {
  confidence: (v) => `${Math.round(v * 100)}%`,
  low_confidence: (v) => `${Math.round(v * 100)}%`,
  iou: (v) => v.toFixed(2),
  min_box_height: (v) => (v > 0 ? `${Math.round(v * 100)}%` : "Off"),
  lost_track_seconds: (v) => `${v.toFixed(1)} s`,
};

function openSettings() {
  const s = S.settings || S.defaults;
  if (!s) {
    toast("Settings are not loaded yet. Check the server connection.", "error");
    return;
  }
  const f = E.form.elements;
  for (const k of Object.keys(RANGES)) {
    f[k].value = s[k];
    $(`#o-${k}`).textContent = RANGES[k](Number(s[k]));
  }
  f.anchor.value = s.anchor;
  f.invert_direction.checked = !!s.invert_direction;
  f.no_capacity.checked = s.max_capacity == null;
  f.max_capacity.value = s.max_capacity ?? "";
  f.max_capacity.disabled = s.max_capacity == null;
  f.show_confidence.checked = !!s.show_confidence;
  f.audio_alerts.checked = !!s.audio_alerts;
  E.formError.textContent = "";
  E.sheet.showModal();
}

function onSettingsInput(e) {
  const name = e.target.name;
  if (RANGES[name]) $(`#o-${name}`).textContent = RANGES[name](Number(e.target.value));
  if (name === "no_capacity") {
    const f = E.form.elements;
    f.max_capacity.disabled = e.target.checked;
    if (!e.target.checked && !f.max_capacity.value) f.max_capacity.value = "50";
  }
  E.formError.textContent = "";
}

function readSettings() {
  const f = E.form.elements;
  const base = S.settings || S.defaults;
  const num = (k) => Number.parseFloat(f[k].value);
  const s = {
    confidence: num("confidence"),
    low_confidence: num("low_confidence"),
    iou: num("iou"),
    min_box_height: num("min_box_height"),
    lost_track_seconds: num("lost_track_seconds"),
    line: { ...base.line },
    invert_direction: f.invert_direction.checked,
    anchor: f.anchor.value === "bottom" ? "bottom" : "center",
    max_capacity: null,
    show_confidence: f.show_confidence.checked,
    audio_alerts: f.audio_alerts.checked,
  };
  if (!f.no_capacity.checked) {
    const cap = Number(f.max_capacity.value);
    if (!Number.isInteger(cap) || cap < 1 || cap > 100000) {
      throw new Error("Capacity limit must be a whole number from 1 to 100000, or tick “No limit”.");
    }
    s.max_capacity = cap;
  }
  if (s.low_confidence >= s.confidence) {
    throw new Error("“Confidence to keep following” must be lower than “Confidence to count a person”.");
  }
  return s;
}

async function submitSettings(saveAsDefault) {
  let s;
  try {
    s = readSettings();
  } catch (err) {
    E.formError.textContent = err.message;
    return;
  }
  if (s.audio_alerts) unlockAudio();
  const buttons = E.sheet.querySelectorAll(".sheet-foot .btn");
  buttons.forEach((b) => (b.disabled = true));
  try {
    if (S.running && socket.open) {
      const reply = nextMessage(["config_applied", "error"], 6000);
      socket.send({ type: "config", settings: s });
      const msg = await reply;
      if (msg.type === "error") throw new Error(msg.message);
    }
    S.settings = s;
    applySettingsToOverlay();
    if (saveAsDefault) {
      S.defaults = await api("/api/settings", { method: "PUT", body: s });
      toast("Saved. New sessions start with these settings.", "ok");
    } else {
      toast(S.running ? "Applied to the running session." : "Applied. The next session uses these settings.", "ok");
    }
    E.sheet.close();
  } catch (err) {
    E.formError.textContent = err.message;
  } finally {
    buttons.forEach((b) => (b.disabled = false));
  }
}
