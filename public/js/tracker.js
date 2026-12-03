// Lightweight ByteTrack-style tracker. Its job here is to make the live count steady:
//  * a person is counted only after they are confirmed (2 hits, or 1 very confident hit)
//  * weak detections (low score) still keep an existing person attached, like ByteTrack's second stage
//  * a person who is missed for a frame or two stays counted, so the number does not flicker
//  * fast movement between slow frames is re-matched by distance, so nobody is counted twice
// There is no face or identity recognition: IDs are temporary numbers that exist only in memory.

import { iou } from './detector.js';

const DEFAULTS = {
  highScore: 0.35,     // detections at or above this can start and update tracks
  lowScore: 0.15,      // detections between lowScore and highScore can only keep existing tracks alive
  matchIoU: 0.25,      // stage 1: overlap needed between a predicted track box and a detection
  lowMatchIoU: 0.4,    // stage 2: overlap needed for a weak detection (stricter, it is less trustworthy)
  jumpDistance: 0.6,   // stage 3: max centre distance (in box heights) for a fast-moving person
  confirmHits: 2,      // frames needed to confirm a new person ...
  instantScore: 0.6,   // ... unless the first detection is this confident
  holdMisses: 2,       // a confirmed person missed for <= this many frames is still counted
  maxMisses: 6,        // forget a person after this many missed frames ...
  maxLostMs: 3000,     // ... or this much time
  mergeIoU: 0.8,       // two visible tracks overlapping this much are the same person
  damping: 0.85,       // how fast a missed person's predicted motion fades
};

export class Tracker {
  constructor(opts = {}) {
    this.opts = { ...DEFAULTS, ...opts };
    this.reset();
  }

  reset() {
    this.tracks = [];
    this.nextId = 1;
    this.lastT = null;
    this.frameMs = 150;
    this.peak = 0;
  }

  setThresholds(highScore, lowScore) {
    this.opts.highScore = highScore;
    this.opts.lowScore = lowScore;
  }

  /** dets: [{x1,y1,x2,y2,score}] (any score >= lowScore). Returns { count, peak, tracks }. */
  update(dets, nowMs) {
    const o = this.opts;
    if (this.lastT !== null) {
      this.frameMs = this.frameMs * 0.7 + Math.min(nowMs - this.lastT, 2000) * 0.3;
    }
    this.lastT = nowMs;

    for (const t of this.tracks) t.pred = shifted(t, t.vx, t.vy);

    const high = dets.filter((d) => d.score >= o.highScore);
    const low = dets.filter((d) => d.score < o.highScore && d.score >= o.lowScore);
    const matchedTracks = new Set();
    const usedHigh = new Set();
    const usedLow = new Set();

    // Stage 1: every track against the confident detections, by overlap.
    for (const [ti, di] of greedy(this.tracks.map((t) => t.pred), high, (a, b) => iou(a, b), o.matchIoU)) {
      this.apply(this.tracks[ti], high[di], nowMs);
      matchedTracks.add(ti);
      usedHigh.add(di);
    }

    // Stage 2: confirmed people still unmatched against weak detections (partly hidden people).
    const idx2 = this.tracks.map((_, i) => i).filter((i) => !matchedTracks.has(i) && this.tracks[i].state === 'confirmed');
    const low2 = low;
    for (const [a, di] of greedy(idx2.map((i) => this.tracks[i].pred), low2, (x, y) => iou(x, y), o.lowMatchIoU)) {
      const ti = idx2[a];
      this.apply(this.tracks[ti], low2[di], nowMs);
      matchedTracks.add(ti);
      usedLow.add(di);
    }

    // Stage 3: fast movers - confirmed people still unmatched vs leftover confident detections, by distance.
    const idx3 = this.tracks.map((_, i) => i).filter((i) => !matchedTracks.has(i) && this.tracks[i].state === 'confirmed');
    const left = high.filter((_, i) => !usedHigh.has(i));
    const leftIdx = high.map((_, i) => i).filter((i) => !usedHigh.has(i));
    const distScore = (a, b) => {
      const ha = a.y2 - a.y1, hb = b.y2 - b.y1;
      const ratio = ha / hb;
      if (ratio < 0.5 || ratio > 2) return 0;
      const dist = Math.hypot((a.x1 + a.x2 - b.x1 - b.x2) / 2, (a.y1 + a.y2 - b.y1 - b.y2) / 2);
      const gate = o.jumpDistance * Math.max(ha, hb);
      return dist < gate ? 1 - dist / gate : 0;
    };
    for (const [a, li] of greedy(idx3.map((i) => this.tracks[i].pred), left, distScore, 1e-6)) {
      const ti = idx3[a];
      this.apply(this.tracks[ti], left[li], nowMs);
      matchedTracks.add(ti);
      usedHigh.add(leftIdx[li]);
    }

    // Unmatched confident detections start new tracks.
    high.forEach((d, i) => {
      if (usedHigh.has(i)) return;
      this.tracks.push({
        id: this.nextId++, x1: d.x1, y1: d.y1, x2: d.x2, y2: d.y2, vx: 0, vy: 0, score: d.score,
        hits: 1, misses: 0, lastMatchT: nowMs, bornT: nowMs,
        state: d.score >= o.instantScore || o.confirmHits <= 1 ? 'confirmed' : 'tentative',
        pred: null,
      });
      matchedTracks.add(this.tracks.length - 1);
    });

    // Everyone else was missed this frame.
    const keep = [];
    this.tracks.forEach((t, i) => {
      if (!matchedTracks.has(i)) {
        t.misses += 1;
        if (t.state === 'tentative') return;                    // unconfirmed and missed: drop
        if (t.misses > o.maxMisses || nowMs - t.lastMatchT > o.maxLostMs) return;
        t.vx *= o.damping; t.vy *= o.damping;
        Object.assign(t, shifted(t, t.vx, t.vy));              // coast along the last motion
      }
      keep.push(t);
    });
    this.tracks = keep;

    // The same person must not be counted twice: merge heavily overlapping visible tracks.
    const visible = this.tracks.filter((t) => this.isVisible(t)).sort((a, b) => b.hits - a.hits);
    const drop = new Set();
    for (let i = 0; i < visible.length; i++) {
      if (drop.has(visible[i])) continue;
      for (let j = i + 1; j < visible.length; j++) {
        if (!drop.has(visible[j]) && iou(visible[i], visible[j]) > o.mergeIoU) drop.add(visible[j]);
      }
    }
    if (drop.size) this.tracks = this.tracks.filter((t) => !drop.has(t));

    const shown = this.tracks.filter((t) => this.isVisible(t));
    this.peak = Math.max(this.peak, shown.length);
    return {
      count: shown.length,
      peak: this.peak,
      frameMs: this.frameMs,
      tracks: shown.map((t) => ({
        id: t.id, x1: t.x1, y1: t.y1, x2: t.x2, y2: t.y2, vx: t.vx, vy: t.vy,
        score: t.score, coasting: t.misses > 0,
      })),
    };
  }

  isVisible(t) {
    return t.state === 'confirmed' && t.misses <= this.opts.holdMisses;
  }

  apply(t, d, nowMs) {
    const cx = (t.x1 + t.x2) / 2, cy = (t.y1 + t.y2) / 2;
    const ncx = (d.x1 + d.x2) / 2, ncy = (d.y1 + d.y2) / 2;
    // velocity = how far the centre moved since the box we stored (per processed frame)
    t.vx = t.vx * 0.5 + (ncx - cx) * 0.5;
    t.vy = t.vy * 0.5 + (ncy - cy) * 0.5;
    t.x1 = d.x1; t.y1 = d.y1; t.x2 = d.x2; t.y2 = d.y2;
    t.score = d.score;
    t.hits += 1;
    t.misses = 0;
    t.lastMatchT = nowMs;
    if (t.state === 'tentative' && (t.hits >= this.opts.confirmHits || d.score >= this.opts.instantScore)) {
      t.state = 'confirmed';
    }
  }
}

function shifted(b, dx, dy) {
  return { x1: b.x1 + dx, y1: b.y1 + dy, x2: b.x2 + dx, y2: b.y2 + dy };
}

/** Greedy assignment, best pair first. Returns [[aIndex, bIndex], ...]. */
function greedy(as, bs, score, threshold) {
  const pairs = [];
  for (let i = 0; i < as.length; i++) {
    for (let j = 0; j < bs.length; j++) {
      const s = score(as[i], bs[j]);
      if (s >= threshold) pairs.push([s, i, j]);
    }
  }
  pairs.sort((p, q) => q[0] - p[0]);
  const ua = new Set(), ub = new Set(), out = [];
  for (const [, i, j] of pairs) {
    if (ua.has(i) || ub.has(j)) continue;
    ua.add(i); ub.add(j); out.push([i, j]);
  }
  return out;
}
