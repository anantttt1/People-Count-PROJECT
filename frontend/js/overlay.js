// Draws detections, track IDs, the counting line (with In / Out arrows) and the heatmap on a
// canvas laid exactly over the video. The line's end points can be dragged with mouse or touch.
//
// Direction rule (matches backend/app/vision/line_counter.py): walking along the line from
// point 1 to point 2 on screen, the right-hand side is the "entry" side; crossing towards it
// is an entry. "Swap in/out" (invert) flips this.

const GREEN = "#29C76F";
const ORANGE = "#FF7518";
const WHITE = "#FFFFFF";
const HANDLE_HIT = 22; // css px, generous for touch
const LINE_HIT = 12;
const FLASH_MS = 1200;

export class Overlay {
  constructor(canvas, { onLineChange } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onLineChange = onLineChange;
    this.w = 0;
    this.h = 0;
    this.tracks = [];
    this.line = { x1: 0.05, y1: 0.55, x2: 0.95, y2: 0.55 };
    this.invert = false;
    this.showConfidence = true;
    this.showBoxes = true;
    this.showHeatmap = false;
    this.heatmap = null;
    this.editable = true;
    this.flash = new Map(); // track id -> {until, kind}
    this.lineFlashUntil = 0;
    this.drag = null;
    this._bindPointer();
  }

  setSize(cssW, cssH) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.w = cssW;
    this.h = cssH;
    this.canvas.width = Math.round(cssW * dpr);
    this.canvas.height = Math.round(cssH * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  markCounted(trackId, kind) {
    const until = performance.now() + FLASH_MS;
    if (trackId != null) this.flash.set(trackId, { until, kind });
    this.lineFlashUntil = until;
  }

  clearTracks() {
    this.tracks = [];
    this.flash.clear();
  }

  // ------------------------------------------------------------------ drawing
  render() {
    const { ctx, w, h } = this;
    if (!w || !h) return;
    ctx.clearRect(0, 0, w, h);
    const now = performance.now();
    if (this.showHeatmap && this.heatmap) this._heatmap();
    this._line(now);
    if (this.showBoxes) for (const t of this.tracks) this._box(t, now);
    for (const [id, f] of this.flash) if (f.until < now) this.flash.delete(id);
  }

  _px(x, y) {
    return [x * this.w, y * this.h];
  }

  _heatmap() {
    const { cols, rows, max, cells } = this.heatmap;
    if (!max) return;
    const cw = this.w / cols;
    const ch = this.h / rows;
    const ctx = this.ctx;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = cells[r][c];
        if (!v) continue;
        ctx.fillStyle = `rgba(255,117,24,${(Math.sqrt(v / max) * 0.55).toFixed(3)})`;
        ctx.fillRect(c * cw, r * ch, Math.ceil(cw), Math.ceil(ch));
      }
    }
  }

  _line(now) {
    const ctx = this.ctx;
    const [ax, ay] = this._px(this.line.x1, this.line.y1);
    const [bx, by] = this._px(this.line.x2, this.line.y2);
    const flashing = now < this.lineFlashUntil;

    ctx.save();
    ctx.lineCap = "round";
    if (flashing) {
      ctx.strokeStyle = "rgba(255,117,24,0.35)";
      ctx.lineWidth = 14;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
    }
    ctx.strokeStyle = ORANGE;
    ctx.lineWidth = 3;
    ctx.setLineDash(this.drag ? [10, 6] : []);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
    ctx.setLineDash([]);

    // In / Out arrows at the middle, perpendicular to the line
    const dx = bx - ax;
    const dy = by - ay;
    const len = Math.hypot(dx, dy) || 1;
    let nx = -dy / len;
    let ny = dx / len;
    if (this.invert) {
      nx = -nx;
      ny = -ny;
    }
    const mx = (ax + bx) / 2;
    const my = (ay + by) / 2;
    this._arrow(mx, my, nx, ny, ORANGE, "In");
    this._arrow(mx, my, -nx, -ny, WHITE, "Out");

    if (this.editable) {
      for (const [x, y] of [[ax, ay], [bx, by]]) {
        ctx.beginPath();
        ctx.arc(x, y, 8, 0, Math.PI * 2);
        ctx.fillStyle = "#101010";
        ctx.fill();
        ctx.lineWidth = 3;
        ctx.strokeStyle = ORANGE;
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  _arrow(mx, my, nx, ny, color, label) {
    const ctx = this.ctx;
    const start = 10;
    const end = 40;
    const sx = mx + nx * start;
    const sy = my + ny * start;
    const ex = mx + nx * end;
    const ey = my + ny * end;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(ex, ey);
    ctx.stroke();
    const px = -ny;
    const py = nx;
    ctx.beginPath();
    ctx.moveTo(ex + nx * 6, ey + ny * 6);
    ctx.lineTo(ex - nx * 3 + px * 6, ey - ny * 3 + py * 6);
    ctx.lineTo(ex - nx * 3 - px * 6, ey - ny * 3 - py * 6);
    ctx.closePath();
    ctx.fill();

    ctx.font = "600 13px 'Space Grotesk', system-ui, sans-serif";
    const tw = ctx.measureText(label).width;
    const lx = ex + nx * 20;
    const ly = ey + ny * 20;
    ctx.fillStyle = "rgba(16,16,16,0.78)";
    ctx.beginPath();
    ctx.roundRect(lx - tw / 2 - 7, ly - 11, tw + 14, 22, 6);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, lx, ly + 1);
    ctx.textAlign = "start";
    ctx.textBaseline = "alphabetic";
  }

  _box(t, now) {
    const ctx = this.ctx;
    const [x1, y1, x2, y2] = t.box;
    const [px1, py1] = this._px(x1, y1);
    const [px2, py2] = this._px(x2, y2);
    const f = this.flash.get(t.id);
    const color = f && f.until > now ? ORANGE : GREEN;
    ctx.lineWidth = 2;
    ctx.strokeStyle = color;
    ctx.strokeRect(px1, py1, px2 - px1, py2 - py1);

    const label = this.showConfidence ? `#${t.id}  ${Math.round(t.score * 100)}%` : `#${t.id}`;
    ctx.font = "600 12px 'JetBrains Mono', ui-monospace, monospace";
    const tw = ctx.measureText(label).width + 10;
    const th = 18;
    const ty = py1 - th >= 0 ? py1 - th : py1;
    ctx.fillStyle = color;
    ctx.fillRect(px1 - 1, ty, tw, th);
    ctx.fillStyle = "#101010";
    ctx.fillText(label, px1 + 4, ty + 13);
  }

  // ------------------------------------------------------------------ dragging the line
  _bindPointer() {
    const c = this.canvas;
    const pos = (e) => {
      const r = c.getBoundingClientRect();
      return [e.clientX - r.left, e.clientY - r.top];
    };
    c.addEventListener("pointerdown", (e) => {
      if (!this.editable) return;
      const [x, y] = pos(e);
      const hit = this._hit(x, y);
      if (!hit) return;
      e.preventDefault();
      c.setPointerCapture(e.pointerId);
      this.drag = { hit, startX: x, startY: y, line: { ...this.line } };
      c.classList.add("dragging");
    });
    c.addEventListener("pointermove", (e) => {
      const [x, y] = pos(e);
      if (!this.drag) {
        c.classList.toggle("can-drag", this.editable && !!this._hit(x, y));
        return;
      }
      this._dragTo(x, y);
      this.render();
    });
    const end = (e) => {
      if (!this.drag) return;
      this.drag = null;
      c.classList.remove("dragging");
      if (c.hasPointerCapture(e.pointerId)) c.releasePointerCapture(e.pointerId);
      this.render();
      if (this.onLineChange) this.onLineChange({ ...this.line });
    };
    c.addEventListener("pointerup", end);
    c.addEventListener("pointercancel", end);
  }

  _hit(x, y) {
    const [ax, ay] = this._px(this.line.x1, this.line.y1);
    const [bx, by] = this._px(this.line.x2, this.line.y2);
    if (Math.hypot(x - ax, y - ay) <= HANDLE_HIT) return "p1";
    if (Math.hypot(x - bx, y - by) <= HANDLE_HIT) return "p2";
    // distance to segment -> drag the whole line
    const dx = bx - ax;
    const dy = by - ay;
    const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1)));
    if (Math.hypot(x - (ax + t * dx), y - (ay + t * dy)) <= LINE_HIT) return "line";
    return null;
  }

  _dragTo(x, y) {
    const clamp = (v) => Math.max(0, Math.min(1, v));
    const nx = clamp(x / this.w);
    const ny = clamp(y / this.h);
    const d = this.drag;
    let next;
    if (d.hit === "p1") next = { ...this.line, x1: nx, y1: ny };
    else if (d.hit === "p2") next = { ...this.line, x2: nx, y2: ny };
    else {
      let ddx = (x - d.startX) / this.w;
      let ddy = (y - d.startY) / this.h;
      const L = d.line;
      ddx = Math.max(-Math.min(L.x1, L.x2), Math.min(1 - Math.max(L.x1, L.x2), ddx));
      ddy = Math.max(-Math.min(L.y1, L.y2), Math.min(1 - Math.max(L.y1, L.y2), ddy));
      next = { x1: L.x1 + ddx, y1: L.y1 + ddy, x2: L.x2 + ddx, y2: L.y2 + ddy };
    }
    // keep the line long enough to be useful (the server rejects very short lines)
    if (Math.abs(next.x1 - next.x2) < 0.04 && Math.abs(next.y1 - next.y2) < 0.04) return;
    for (const k of Object.keys(next)) next[k] = Math.round(next[k] * 1000) / 1000;
    this.line = next;
  }
}
