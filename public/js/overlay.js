// Draws the detection boxes over the video. Between two AI results the boxes keep moving along each
// person's last motion, so they stay glued to people even when the AI runs at a few frames per second.

const GREEN = '#29c76f';
const INK = '#101010';

export class Overlay {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.dpr = 1;
  }

  /** Match the canvas resolution to its on-screen size (call on resize). */
  resize() {
    const r = this.canvas.getBoundingClientRect();
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(r.width * this.dpr));
    const h = Math.max(1, Math.round(r.height * this.dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  clear() {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  /** s = { tracks, videoW, videoH, mirror, showScore, now, updatedAt, frameMs } */
  draw(s) {
    const { ctx, canvas, dpr } = this;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!s.tracks.length || !s.videoW) return;

    const sx = canvas.width / s.videoW;
    const sy = canvas.height / s.videoH;
    const k = Math.max(0, Math.min(1, (s.now - s.updatedAt) / Math.max(60, s.frameMs)));
    ctx.lineJoin = 'round';
    ctx.font = `600 ${11 * dpr}px "JetBrains Mono", ui-monospace, monospace`;
    ctx.textBaseline = 'middle';

    for (const t of s.tracks) {
      let x1 = (t.x1 + t.vx * k) * sx;
      let x2 = (t.x2 + t.vx * k) * sx;
      const y1 = (t.y1 + t.vy * k) * sy;
      const y2 = (t.y2 + t.vy * k) * sy;
      if (s.mirror) { const a = canvas.width - x2; x2 = canvas.width - x1; x1 = a; }
      const w = x2 - x1;
      const h = y2 - y1;
      const arm = Math.max(8 * dpr, Math.min(w, h) * 0.22);

      ctx.globalAlpha = t.coasting ? 0.55 : 1;
      ctx.strokeStyle = GREEN;
      ctx.lineWidth = 1 * dpr;
      ctx.globalAlpha *= 0.4;
      ctx.strokeRect(x1, y1, w, h);
      ctx.globalAlpha = t.coasting ? 0.55 : 1;
      ctx.lineWidth = 2.5 * dpr;
      ctx.lineCap = 'round';
      ctx.beginPath();
      for (const [cx, cy, dx, dy] of [[x1, y1, 1, 1], [x2, y1, -1, 1], [x1, y2, 1, -1], [x2, y2, -1, -1]]) {
        ctx.moveTo(cx + dx * arm, cy);
        ctx.lineTo(cx, cy);
        ctx.lineTo(cx, cy + dy * arm);
      }
      ctx.stroke();

      const label = s.showScore ? `#${t.id}  ${Math.round(t.score * 100)}%` : `#${t.id}`;
      const pad = 5 * dpr;
      const lw = ctx.measureText(label).width + pad * 2;
      const lh = 17 * dpr;
      const ly = y1 - lh - 3 * dpr >= 0 ? y1 - lh - 3 * dpr : y1 + 3 * dpr;
      ctx.fillStyle = GREEN;
      ctx.fillRect(x1, ly, lw, lh);
      ctx.fillStyle = INK;
      ctx.fillText(label, x1 + pad, ly + lh / 2 + 0.5 * dpr);
    }
    ctx.globalAlpha = 1;
  }
}
