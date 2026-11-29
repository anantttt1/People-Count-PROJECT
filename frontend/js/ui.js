// Small DOM helpers shared by every page.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

/** el("li", {class: "x", text: "hi"}, child, ...) - never uses innerHTML for data. */
export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "text") node.textContent = v;
    else if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
}

const ICONS = {
  entry: "M8 2v10M3.5 8 8 12.5 12.5 8",
  exit: "M8 14V4M3.5 8 8 3.5 12.5 8",
  alert: "M8 2.5 14 13H2L8 2.5ZM8 6.5v3M8 11.2v.1",
  check: "M3 8.5 6.5 12 13 4.5",
  info: "M8 7v5M8 4.2v.1",
};
export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("d", ICONS[name] || ICONS.info);
  p.setAttribute("fill", "none");
  p.setAttribute("stroke", "currentColor");
  p.setAttribute("stroke-width", "1.8");
  p.setAttribute("stroke-linecap", "round");
  p.setAttribute("stroke-linejoin", "round");
  svg.append(p);
  return svg;
}

export function setStatus(node, tone, value) {
  node.dataset.tone = tone;
  node.querySelector("b").textContent = value;
}

const timeFmt = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const dateTimeFmt = new Intl.DateTimeFormat(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
export const fmtTime = (d) => timeFmt.format(d instanceof Date ? d : new Date(d));
export const fmtDateTime = (d) => dateTimeFmt.format(d instanceof Date ? d : new Date(d));
export const fmtHour = (h) => `${String(h).padStart(2, "0")}:00`;

export function fmtDuration(ms) {
  if (!Number.isFinite(ms) || ms < 0) return "";
  const s = Math.round(ms / 1000);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (h) return `${h} h ${m} min`;
  if (m) return `${m} min ${s % 60} s`;
  return `${s} s`;
}

export function toast(message, tone = "info", ms = 4500) {
  let box = $(".toasts");
  if (!box) {
    box = el("div", { class: "toasts", role: "status", "aria-live": "polite" });
    document.body.append(box);
  }
  const t = el("div", { class: "toast", text: message });
  t.dataset.tone = tone;
  box.append(t);
  setTimeout(() => t.remove(), ms);
}

/** Promise-based confirm using the page's <dialog id="confirm-dialog">. */
export function confirmDialog({ title, body, confirm = "Confirm", danger = false }) {
  const dlg = $("#confirm-dialog");
  $("h2", dlg).textContent = title;
  $("p", dlg).textContent = body;
  const ok = $("[data-confirm]", dlg);
  ok.textContent = confirm;
  ok.className = danger ? "btn btn-danger" : "btn btn-primary";
  return new Promise((resolve) => {
    const done = (value) => {
      dlg.removeEventListener("close", onClose);
      resolve(value);
    };
    const onClose = () => done(dlg.returnValue === "confirm");
    dlg.addEventListener("close", onClose);
    dlg.returnValue = "";
    dlg.showModal();
    $("[data-cancel]", dlg).focus();
  });
}

export function debounce(fn, ms) {
  let t;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}
