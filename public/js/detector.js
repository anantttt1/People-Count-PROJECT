// Pre- and post-processing for YOLO person detection. Mirrors the Python version that was tested
// in server-version/backend/app/vision/detector.py (same letterbox, same output handling).
//
// Everything except `Preprocessor` is pure, so it runs (and is tested) in Node.

export const GRAY = 114; // Ultralytics' letterbox padding colour

/** Where the camera frame lands inside the square model input. */
export function letterboxParams(srcW, srcH, size = 640) {
  const gain = Math.min(size / srcW, size / srcH);
  const nw = Math.max(1, Math.round(srcW * gain));
  const nh = Math.max(1, Math.round(srcH * gain));
  return {
    srcW, srcH, size, gain, nw, nh,
    padX: Math.floor((size - nw) / 2),
    padY: Math.floor((size - nh) / 2),
  };
}

/** RGBA canvas pixels -> planar float32 RGB (0..1) in `out` (length 3 * size * size). */
export function rgbaToCHW(rgba, size, out) {
  const n = size * size;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    out[i] = rgba[p] / 255;
    out[n + i] = rgba[p + 1] / 255;
    out[2 * n + i] = rgba[p + 2] / 255;
  }
  return out;
}

/** Draws a video frame / image onto a grey square canvas and returns the model input. */
export class Preprocessor {
  constructor(size = 640) {
    this.size = size;
    this.canvas = typeof OffscreenCanvas !== 'undefined'
      ? new OffscreenCanvas(size, size)
      : Object.assign(document.createElement('canvas'), { width: size, height: size });
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
  }

  /** `source` = <video>, <img>, <canvas> or ImageBitmap. Writes into `out`, returns letterbox info. */
  run(source, srcW, srcH, out) {
    const { ctx, size } = this;
    const lb = letterboxParams(srcW, srcH, size);
    ctx.fillStyle = `rgb(${GRAY},${GRAY},${GRAY})`;
    ctx.fillRect(0, 0, size, size);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(source, 0, 0, srcW, srcH, lb.padX, lb.padY, lb.nw, lb.nh);
    rgbaToCHW(ctx.getImageData(0, 0, size, size).data, size, out);
    return lb;
  }
}

export function iou(a, b) {
  const w = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1);
  const h = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  if (w <= 0 || h <= 0) return 0;
  const inter = w * h;
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

/** Greedy non-maximum suppression (highest score first). */
export function nms(dets, iouThr) {
  const sorted = [...dets].sort((a, b) => b.score - a.score);
  const keep = [];
  for (const d of sorted) {
    if (keep.every((k) => iou(k, d) < iouThr)) keep.push(d);
  }
  return keep;
}

/**
 * Turns the raw model output into person boxes in camera-frame pixels.
 *  - YOLO26 (end-to-end, NMS already inside the model): dims [1, N, 6] = x1 y1 x2 y2 score class
 *  - YOLO11 / v8 style: dims [1, 4 + classes, anchors] (or transposed), NMS is applied here
 * opts: minScore, personClass, iouThr, minHeightFrac
 */
export function parseDetections(data, dims, lb, opts = {}) {
  const { minScore = 0.2, personClass = 0, iouThr = 0.5, minHeightFrac = 0 } = opts;
  let boxes = [];

  if (dims.length === 3 && dims[2] === 6) {
    const n = dims[1];
    for (let i = 0; i < n; i++) {
      const o = i * 6;
      if (Math.round(data[o + 5]) !== personClass) continue;
      const score = data[o + 4];
      if (!(score >= minScore)) continue;
      boxes.push({ x1: data[o], y1: data[o + 1], x2: data[o + 2], y2: data[o + 3], score });
    }
  } else if (dims.length === 3) {
    const channelsFirst = dims[1] < dims[2];
    const c = channelsFirst ? dims[1] : dims[2];
    const n = channelsFirst ? dims[2] : dims[1];
    const at = (ch, i) => (channelsFirst ? data[ch * n + i] : data[i * c + ch]);
    for (let i = 0; i < n; i++) {
      const score = at(4 + personClass, i);
      if (!(score >= minScore)) continue;
      const cx = at(0, i), cy = at(1, i), w = at(2, i), h = at(3, i);
      boxes.push({ x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2, score });
    }
    boxes = nms(boxes, iouThr).slice(0, 300);
  } else {
    throw new Error(`Unexpected model output shape [${dims.join(', ')}]`);
  }

  const out = [];
  for (const b of boxes) {
    const x1 = clamp((b.x1 - lb.padX) / lb.gain, 0, lb.srcW);
    const x2 = clamp((b.x2 - lb.padX) / lb.gain, 0, lb.srcW);
    const y1 = clamp((b.y1 - lb.padY) / lb.gain, 0, lb.srcH);
    const y2 = clamp((b.y2 - lb.padY) / lb.gain, 0, lb.srcH);
    if (x2 - x1 <= 1 || y2 - y1 <= 1) continue;
    if (y2 - y1 < minHeightFrac * lb.srcH) continue;
    out.push({ x1, y1, x2, y2, score: b.score });
  }
  return out.sort((a, b) => b.score - a.score);
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}
