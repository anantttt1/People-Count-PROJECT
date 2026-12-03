// Analytics page. All numbers come from the REST API, which computes them from stored events,
// sessions and snapshots in the viewer's time zone. Nothing here is estimated or generated.

import { api, ensureAuth, promptLogin, timeZone, wireLogout } from "./api.js";
import { COLORS, crossingsChart, lineChart, setCrossings } from "./charts.js";
import { $, confirmDialog, el, fmtDateTime, fmtDuration, fmtHour, fmtTime, icon, setStatus, toast } from "./ui.js";

const TZ = timeZone();
const PAGE = 20;
const REFRESH_MS = 30000;

const E = {
  stLive: $("#st-live"), stDb: $("#st-db"), tz: $("#tz-name"), updated: $("#updated"), refresh: $("#btn-refresh"),
  tIn: $("#t-in"), tOut: $("#t-out"), tMax: $("#t-max"), tPeak: $("#t-peak"), tAlerts: $("#t-alerts"),
  hourlyDate: $("#hourly-date"), hourlyEmpty: $("#hourly-empty"),
  dailyRange: $("#daily-range"), dailyEmpty: $("#daily-empty"),
  weeklyRange: $("#weekly-range"), weeklyEmpty: $("#weekly-empty"),
  peakRange: $("#peak-range"), peakStrip: $("#peak-strip"), peakAxis: $("#peak-axis"), peakList: $("#peak-list"),
  peakEmpty: $("#peak-empty"), peakCaption: $("#peak-caption"),
  sessionsBody: $("#sessions-body"), sessionsEmpty: $("#sessions-empty"), sessionsRange: $("#sessions-range"),
  prev: $("#sessions-prev"), next: $("#sessions-next"),
  detail: $("#detail"), detailTitle: $("#detail-title"), detailKv: $("#detail-kv"), detailHeatmap: $("#detail-heatmap"),
  detailEmpty: $("#detail-empty"), detailDelete: $("#detail-delete"), detailClose: $("#detail-close"),
  log: $("#log"), logEmpty: $("#log-empty"),
  exStart: $("#ex-start"), exEnd: $("#ex-end"), exEvents: $("#ex-events"), exSessions: $("#ex-sessions"),
  exDaily: $("#ex-daily"), exError: $("#ex-error"),
};

const S = { offset: 0, selected: null, selectedRow: null };
const charts = {};

const pad = (n) => String(n).padStart(2, "0");
const localDate = (d = new Date()) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
const parseDay = (s) => {
  const [y, m, d] = s.split("-").map(Number);
  return new Date(y, m - 1, d);
};
const dayFmt = new Intl.DateTimeFormat(undefined, { day: "numeric", month: "short" });
const weekdayFmt = new Intl.DateTimeFormat(undefined, { weekday: "short", day: "numeric" });
const qs = (params = {}) => new URLSearchParams({ tz: TZ, ...params }).toString();

// ------------------------------------------------------------------ boot
init();

async function init() {
  wireLogout();
  E.tz.textContent = TZ;
  const today = localDate();
  E.hourlyDate.value = today;
  E.hourlyDate.max = today;
  const weekAgo = new Date();
  weekAgo.setDate(weekAgo.getDate() - 6);
  E.exStart.value = localDate(weekAgo);
  E.exEnd.value = today;
  E.exStart.max = E.exEnd.max = today;

  if (window.Chart) {
    charts.hourly = crossingsChart($("#hourly-chart"));
    charts.daily = crossingsChart($("#daily-chart"));
    charts.weekly = crossingsChart($("#weekly-chart"));
    charts.detail = lineChart($("#detail-chart"), "Occupancy", COLORS.occupancy);
    charts.detail.data.datasets.push({
      label: "Most in view", data: [], borderColor: COLORS.entries, backgroundColor: COLORS.entries,
      pointRadius: 0, borderWidth: 1.5, tension: 0.25, borderDash: [4, 3],
    });
  } else {
    for (const p of [E.hourlyEmpty, E.dailyEmpty, E.weeklyEmpty]) {
      p.textContent = "The chart library didn't load. Reload the page.";
      p.hidden = false;
    }
  }
  for (let h = 0; h < 24; h++) E.peakAxis.append(el("span", { text: pad(h) }));
  bind();

  try {
    await ensureAuth();
  } catch (err) {
    setStatus(E.stDb, "error", "Unreachable");
    E.updated.textContent = err.message;
    return;
  }
  document.addEventListener("auth-required", () => promptLogin().then(loadAll));
  await loadAll();
  setInterval(refreshLive, REFRESH_MS);
}

function bind() {
  E.refresh.addEventListener("click", loadAll);
  E.hourlyDate.addEventListener("change", loadHourly);
  E.dailyRange.addEventListener("change", loadDaily);
  E.weeklyRange.addEventListener("change", loadWeekly);
  E.peakRange.addEventListener("change", loadPeak);
  E.prev.addEventListener("click", () => {
    S.offset = Math.max(0, S.offset - PAGE);
    loadSessions();
  });
  E.next.addEventListener("click", () => {
    S.offset += PAGE;
    loadSessions();
  });
  E.detailClose.addEventListener("click", closeDetail);
  E.detailDelete.addEventListener("click", deleteSelected);
  E.exEvents.addEventListener("click", () => {
    E.exError.textContent = "";
    if (!E.exStart.value || !E.exEnd.value) {
      E.exError.textContent = "Choose both dates.";
      return;
    }
    if (E.exEnd.value < E.exStart.value) {
      E.exError.textContent = "The end date is before the start date.";
      return;
    }
    download(`/api/export/events.csv?${qs({ start: E.exStart.value, end: E.exEnd.value })}`, E.exEvents);
  });
  E.exSessions.addEventListener("click", () => download(`/api/export/sessions.csv?${qs()}`, E.exSessions));
  E.exDaily.addEventListener("click", () => download(`/api/export/daily.csv?${qs({ days: 30 })}`, E.exDaily));
  window.addEventListener("resize", () => S.selected && drawHeatmap(S.selected));
}

async function loadAll() {
  E.refresh.disabled = true;
  await Promise.allSettled([
    loadSummary(), loadHealth(), loadHourly(), loadDaily(), loadWeekly(), loadPeak(), loadSessions(), loadLog(),
  ]);
  E.refresh.disabled = false;
  E.updated.textContent = `Updated ${fmtTime(new Date())}`;
}

/** Periodic refresh of the parts that change while sessions run. */
async function refreshLive() {
  if (document.hidden) return;
  const jobs = [loadSummary(), loadHealth(), loadLog()];
  if (E.hourlyDate.value === localDate()) jobs.push(loadHourly());
  if (S.offset === 0) jobs.push(loadSessions());
  await Promise.allSettled(jobs);
  E.updated.textContent = `Updated ${fmtTime(new Date())}`;
}

function failed(target, err) {
  if (target) {
    target.textContent = `Couldn't load: ${err.message}`;
    target.hidden = false;
  }
}

// ------------------------------------------------------------------ status + today
async function loadHealth() {
  try {
    const h = await api("/api/health");
    const ok = h.storage === "ok";
    const backend = h.details?.storage?.backend;
    setStatus(E.stDb, ok ? "ok" : "error", ok ? (backend === "supabase" ? "Supabase" : backend === "sqlite" ? "Local" : "OK") : "Error");
    const queued = h.details?.storage?.queue?.pending;
    E.stDb.title = ok ? "" : `The database is unavailable${queued ? `; ${queued} writes are queued` : ""}.`;
  } catch {
    setStatus(E.stDb, "error", "Unknown");
  }
}

async function loadSummary() {
  try {
    const s = await api(`/api/analytics/summary?${qs()}`);
    E.tIn.textContent = s.entries;
    E.tOut.textContent = s.exits;
    E.tMax.textContent = s.max_occupancy ?? "–";
    if (s.busiest_hour == null) {
      E.tPeak.textContent = "–";
    } else {
      E.tPeak.replaceChildren(`${fmtHour(s.busiest_hour)}`, el("small", { text: `${s.busiest_hour_traffic} crossings` }));
    }
    E.tAlerts.textContent = s.capacity_alerts;
    setStatus(E.stLive, s.live_sessions ? "ok" : "idle", String(s.live_sessions));
  } catch (err) {
    for (const n of [E.tIn, E.tOut, E.tMax, E.tPeak, E.tAlerts]) n.textContent = "–";
    E.updated.textContent = `Couldn't load today's numbers: ${err.message}`;
  }
}

// ------------------------------------------------------------------ charts
async function loadHourly() {
  if (!charts.hourly) return;
  try {
    const d = await api(`/api/analytics/hourly?${qs({ date: E.hourlyDate.value || localDate() })}`);
    setCrossings(charts.hourly, d.hours.map((h) => fmtHour(h.hour)), d.hours.map((h) => h.entries), d.hours.map((h) => h.exits));
    E.hourlyEmpty.textContent = "No line crossings on this day.";
    E.hourlyEmpty.hidden = d.hours.some((h) => h.traffic > 0);
  } catch (err) {
    failed(E.hourlyEmpty, err);
  }
}

async function loadDaily() {
  if (!charts.daily) return;
  try {
    const days = Number(E.dailyRange.value);
    const d = await api(`/api/analytics/daily?${qs({ days })}`);
    const fmt = days <= 14 ? weekdayFmt : dayFmt;
    setCrossings(charts.daily, d.days.map((r) => fmt.format(parseDay(r.date))), d.days.map((r) => r.entries), d.days.map((r) => r.exits));
    E.dailyEmpty.textContent = "No line crossings in this period.";
    E.dailyEmpty.hidden = d.days.some((r) => r.traffic > 0);
  } catch (err) {
    failed(E.dailyEmpty, err);
  }
}

async function loadWeekly() {
  if (!charts.weekly) return;
  try {
    const d = await api(`/api/analytics/weekly?${qs({ weeks: Number(E.weeklyRange.value) })}`);
    setCrossings(charts.weekly, d.weeks.map((w) => dayFmt.format(parseDay(w.week_start))), d.weeks.map((w) => w.entries), d.weeks.map((w) => w.exits));
    E.weeklyEmpty.textContent = "No line crossings in this period.";
    E.weeklyEmpty.hidden = d.weeks.some((w) => w.traffic > 0);
  } catch (err) {
    failed(E.weeklyEmpty, err);
  }
}

async function loadPeak() {
  try {
    const days = Number(E.peakRange.value);
    const d = await api(`/api/analytics/peak-hours?${qs({ days })}`);
    const max = Math.max(0, ...d.hours.map((h) => h.traffic));
    const top = new Set(d.peak.map((p) => p.hour));
    E.peakStrip.replaceChildren(
      ...d.hours.map((h) => {
        const cell = el("div", {
          class: top.has(h.hour) ? "top" : "",
          title: `${fmtHour(h.hour)}–${fmtHour((h.hour + 1) % 24)}: ${h.traffic} crossings, ${h.avg_per_day} per day on average`,
        });
        if (h.traffic > 0) cell.style.background = `rgba(255, 117, 24, ${(0.15 + 0.85 * (h.traffic / max)).toFixed(3)})`;
        return cell;
      }),
    );
    E.peakList.replaceChildren(
      ...d.peak.map((p) => el("li", {},
        el("span", { text: `${fmtHour(p.hour)}–${fmtHour((p.hour + 1) % 24)}` }),
        el("span", { class: "num", text: `${p.traffic} crossings · ${p.avg_per_day}/day` }),
      )),
    );
    E.peakEmpty.hidden = max > 0;
    E.peakCaption.textContent = `Crossings (entries + exits) per hour of the day over the last ${days} days, ${d.active_days} of them with activity. Darker means busier.`;
    E.peakStrip.setAttribute(
      "aria-label",
      d.peak.length ? `Busiest hours: ${d.peak.map((p) => `${fmtHour(p.hour)} (${p.traffic} crossings)`).join(", ")}` : "No traffic in this period",
    );
  } catch (err) {
    failed(E.peakEmpty, err);
  }
}

// ------------------------------------------------------------------ sessions
const STATUS_TEXT = { running: "Running", completed: "Completed", interrupted: "Interrupted" };

function duration(s) {
  const start = Date.parse(s.started_at);
  if (s.ended_at) return fmtDuration(Date.parse(s.ended_at) - start);
  if (s.live) return `${fmtDuration(Date.now() - start)} so far`;
  return "–";
}

async function loadSessions() {
  try {
    const d = await api(`/api/sessions?limit=${PAGE + 1}&offset=${S.offset}`);
    const rows = d.sessions.slice(0, PAGE);
    const more = d.sessions.length > PAGE;
    if (!rows.length && S.offset > 0) {
      S.offset = Math.max(0, S.offset - PAGE);
      return loadSessions();
    }
    E.sessionsBody.replaceChildren(...rows.map(sessionRow));
    E.sessionsEmpty.hidden = rows.length > 0 || S.offset > 0;
    E.prev.disabled = S.offset === 0;
    E.next.disabled = !more;
    E.sessionsRange.textContent = rows.length ? `${S.offset + 1}–${S.offset + rows.length}` : "";
  } catch (err) {
    E.sessionsEmpty.textContent = `Couldn't load sessions: ${err.message}`;
    E.sessionsEmpty.hidden = false;
  }
}

function sessionRow(s) {
  const status = s.live ? "running" : s.status;
  const tr = el("tr", { tabindex: "0", "aria-selected": S.selected?.id === s.id ? "true" : "false" },
    el("td", { text: s.name }),
    el("td", { text: fmtDateTime(s.started_at) }),
    el("td", { text: duration(s) }),
    el("td", { class: "num", text: s.total_entries }),
    el("td", { class: "num", text: s.total_exits }),
    el("td", { class: "num", text: s.max_occupancy }),
    el("td", { class: "num", text: s.peak_live_count }),
    el("td", {}, el("span", { class: "badge", "data-status": status, text: STATUS_TEXT[status] || status })),
  );
  const open = () => openDetail(s.id, tr);
  tr.addEventListener("click", open);
  tr.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      open();
    }
  });
  return tr;
}

async function openDetail(id, tr) {
  let s;
  try {
    s = await api(`/api/sessions/${encodeURIComponent(id)}`);
  } catch (err) {
    toast(`Couldn't open the session: ${err.message}`, "error");
    return;
  }
  S.selected = s;
  for (const row of E.sessionsBody.children) row.setAttribute("aria-selected", "false");
  if (tr) tr.setAttribute("aria-selected", "true");
  S.selectedRow = tr;

  E.detailTitle.textContent = s.name;
  const st = s.settings || {};
  const kv = [
    ["Started", fmtDateTime(s.started_at)],
    ["Ended", s.ended_at ? fmtDateTime(s.ended_at) : s.live ? "Still running" : "Not recorded (server stopped)"],
    ["Duration", duration(s)],
    ["Entries / exits", `${s.total_entries} / ${s.total_exits}`],
    ["Occupancy at end", String(s.total_entries - s.total_exits)],
    ["Most inside", String(s.max_occupancy)],
    ["Most in view", String(s.peak_live_count)],
    ["Frames analysed", String(s.frames_processed ?? 0)],
    ["Model", s.detector || "–"],
    ["Confidence", st.confidence != null ? `${Math.round(st.confidence * 100)}% (keep following ${Math.round(st.low_confidence * 100)}%)` : "–"],
    ["Capacity limit", st.max_capacity ?? "None"],
    ["Counting point", st.anchor === "bottom" ? "Feet" : "Body centre"],
  ];
  E.detailKv.replaceChildren(...kv.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: String(v) })]));
  E.detailDelete.disabled = !!s.live;
  E.detailDelete.title = s.live ? "Stop this session on the Live counter page before deleting it" : "";
  E.detail.hidden = false;
  drawHeatmap(s);
  drawSnapshots(s.snapshots || []);
  E.detail.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
}

function closeDetail() {
  E.detail.hidden = true;
  S.selected = null;
  for (const row of E.sessionsBody.children) row.setAttribute("aria-selected", "false");
  S.selectedRow?.focus();
}

async function deleteSelected() {
  const s = S.selected;
  if (!s) return;
  const ok = await confirmDialog({
    title: `Delete “${s.name}”?`,
    body: `This permanently removes the session and its ${s.total_entries + s.total_exits} recorded crossings from the database. Analytics will no longer include them.`,
    confirm: "Delete session",
    danger: true,
  });
  if (!ok) return;
  try {
    await api(`/api/sessions/${encodeURIComponent(s.id)}`, { method: "DELETE" });
    toast("Session deleted.", "ok");
    closeDetail();
    await loadAll();
  } catch (err) {
    toast(`Couldn't delete: ${err.message}`, "error");
  }
}

function drawHeatmap(s) {
  const canvas = E.detailHeatmap;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (!w || !h) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#0b0b0b";
  ctx.fillRect(0, 0, w, h);

  const hm = s.heatmap;
  if (hm && hm.max > 0) {
    const cw = w / hm.cols;
    const ch = h / hm.rows;
    for (let r = 0; r < hm.rows; r++) {
      for (let c = 0; c < hm.cols; c++) {
        const v = hm.cells[r][c];
        if (!v) continue;
        ctx.fillStyle = `rgba(255,117,24,${(0.08 + Math.sqrt(v / hm.max) * 0.82).toFixed(3)})`;
        ctx.fillRect(c * cw + 0.5, r * ch + 0.5, Math.ceil(cw) - 1, Math.ceil(ch) - 1);
      }
    }
  } else {
    ctx.fillStyle = "#8f8f8f";
    ctx.font = "14px 'Space Grotesk', system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("No detections recorded in this session", w / 2, h / 2);
    ctx.textAlign = "start";
  }
  const line = s.settings?.line;
  if (line) {
    ctx.save();
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 6]);
    ctx.beginPath();
    ctx.moveTo(line.x1 * w, line.y1 * h);
    ctx.lineTo(line.x2 * w, line.y2 * h);
    ctx.stroke();
    ctx.restore();
  }
}

function drawSnapshots(snaps) {
  if (!charts.detail) return;
  const c = charts.detail;
  c.data.labels = snaps.map((p) => fmtTime(p.captured_at));
  c.data.datasets[0].data = snaps.map((p) => p.occupancy);
  c.data.datasets[1].data = snaps.map((p) => p.max_live_count);
  c.update();
  E.detailEmpty.hidden = snaps.length > 0;
}

// ------------------------------------------------------------------ event log
const LOG_LABELS = {
  entry: ["Entry", "entry"],
  exit: ["Exit", "exit"],
  capacity_exceeded: ["Capacity exceeded", "alert"],
  capacity_cleared: ["Back under capacity", "check"],
};

async function loadLog() {
  try {
    const { events } = await api("/api/events/recent?limit=50");
    const today = localDate();
    E.log.replaceChildren(
      ...events.map((ev) => {
        const [label, glyph] = LOG_LABELS[ev.event_type] || [ev.event_type, "info"];
        const when = new Date(ev.occurred_at);
        return el("li", { class: ev.event_type },
          el("span", { class: "glyph" }, icon(glyph)),
          el("span", { class: "what" }, label, el("small", { text: `${ev.session_name} · ${ev.occupancy_after} inside` })),
          el("time", { datetime: when.toISOString(), text: localDate(when) === today ? fmtTime(when) : fmtDateTime(when) }),
        );
      }),
    );
    E.logEmpty.hidden = events.length > 0;
  } catch (err) {
    failed(E.logEmpty, err);
  }
}

// ------------------------------------------------------------------ CSV download
async function download(url, button) {
  E.exError.textContent = "";
  button.disabled = true;
  try {
    const res = await fetch(url, { credentials: "same-origin" });
    if (res.status === 401) {
      document.dispatchEvent(new CustomEvent("auth-required"));
      throw new Error("Sign in and try again.");
    }
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error((data && typeof data.detail === "string" && data.detail) || `Export failed (${res.status})`);
    }
    const blob = await res.blob();
    const name = /filename="([^"]+)"/.exec(res.headers.get("content-disposition") || "")?.[1] || "smartvision-export.csv";
    const href = URL.createObjectURL(blob);
    const a = el("a", { href, download: name });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(href), 10000);
  } catch (err) {
    E.exError.textContent = err.message;
  } finally {
    button.disabled = false;
  }
}
