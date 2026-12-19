// Lightweight ByteTrack-style tracker. Its job is to decide, steadily, who is really a person:
//  * a new candidate is judged on EVIDENCE over several frames, not on one frame: its average score over
//    the last few frames must reach `confirmEv`, it must have been seen at least `minHits` times, and at
//    least one frame must have been clearly confident (`peakMin`). A very confident box (`instantScore`) is
//    counted at once. So a person who is partly hidden or sitting (scores around 0.3 to 0.5) is still counted
//    once they stay visible, while a one-frame flicker or a persistently weak "maybe" is not.
//  * weak detections (low score) still keep an existing person attached, like ByteTrack's second stage
//  * a person who is missed for a frame or two stays counted, so the number does not flicker
//  * fast movement between slow frames is re-matched by distance, so nobody is counted twice
// There is no face or identity recognition: IDs are temporary numbers that exist only in memory.

import { iou } from './detector.js';

const DEFAULTS = {
  startScore: 0.25,    // detections at or above this can start and update tracks (a start only: counting needs evidence)
  lowScore: 0.12,      // detections between lowScore and startScore can only keep confirmed tracks alive
  confirmEv: 0.25,     // a candidate is counted when its average score over recent frames reaches this ...
  evMin: 3,            // ... where a young candidate is averaged over at least this many frames (one lucky frame is not enough)
  evWindow: 6,         // how many recent frames count as evidence
  minHits: 2,          // ... and it must have been detected at least this many times ...
  peakMin: 0.35,       // ... with at least one detection this confident
  instantScore: 0.65,  // a first detection this confident is counted immediately
  tentMisses: 2,       // an unconfirmed candidate survives this many missed frames
  matchIoU: 0.25,      // stage 1: overlap needed between a predicted track box and a detection
  lowMatchIoU: 0.4,    // stage 2: overlap needed for a weak detection (stricter, it is less trustworthy)
  jumpDistance: 0.6,   // stage 3: max centre distance (in box heights) for a fast-moving person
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

  /** The user's "minimum confidence" (0.2 to 0.7, default 0.35) sets every threshold above in one go. */
  setConfidence(c) {
    const o = this.opts;
    const r = (v) => Math.round(v * 100) / 100;
    o.startScore = r(Math.max(0.15, c - 0.10));
    o.confirmEv = r(Math.max(0.15, c - 0.10));
    o.peakMin = r(c);
    o.instantScore = r(Math.min(0.95, c + 0.30));
    o.lowScore = r(Math.max(0.10, c - 0.23));
  }

  /** dets: [{x1,y1,x2,y2,score}] (any score >= opts.lowScore). Returns { count, peak, tracks }. */
  update(dets, nowMs) {
    const o = this.opts;
    if (this.lastT !== null) {
      this.frameMs = this.frameMs * 0.7 + Math.min(nowMs - this.lastT, 2000) * 0.3;
    }
    this.lastT = nowMs;

    for (const t of this.tracks) t.pred = shifted(t, t.vx, t.vy);

    const high = dets.filter((d) => d.score >= o.startScore);
    const low = dets.filter((d) => d.score < o.startScore && d.score >= o.lowScore);
    const matchedTracks = new Set();
    const usedHigh = new Set();
    const usedLow = new Set();

    // Stage 1: every track (candidates too) against the detections that may start a track, by overlap.
    for (const [ti, di] of greedy(this.tracks.map((t) => t.pred), high, (a, b) => iou(a, b), o.matchIoU)) {
      this.apply(this.tracks[ti], high[di], nowMs);
      matchedTracks.add(ti);
      usedHigh.add(di);
    }

    // Stage 2: confirmed people still unmatched against weaker detections (partly hidden people).
    const idx2 = this.tracks.map((_, i) => i).filter((i) => !matchedTracks.has(i) && this.tracks[i].state === 'confirmed');
    const low2 = low;
    for (const [a, di] of greedy(idx2.map((i) => this.tracks[i].pred), low2, (x, y) => iou(x, y), o.lowMatchIoU)) {
      const ti = idx2[a];
      this.apply(this.tracks[ti], low2[di], nowMs);
      matchedTracks.add(ti);
      usedLow.add(di);
    }

    // Stage 3: fast movers - confirmed people still unmatched vs leftover detections, by distance.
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

    // Unmatched detections start new candidates.
    high.forEach((d, i) => {
      if (usedHigh.has(i)) return;
      this.tracks.push({
        id: this.nextId++, x1: d.x1, y1: d.y1, x2: d.x2, y2: d.y2, vx: 0, vy: 0, score: d.score,
        hits: 1, misses: 0, lastMatchT: nowMs, bornT: nowMs, hist: [d.score], peak: d.score,
        state: d.score >= o.instantScore ? 'confirmed' : 'tentative',
        pred: null,
      });
      matchedTracks.add(this.tracks.length - 1);
    });

    // Everyone else was missed this frame.
    const keep = [];
    this.tracks.forEach((t, i) => {
      if (!matchedTracks.has(i)) {
        t.misses += 1;
        t.hist.push(0);
        if (t.hist.length > o.evWindow) t.hist.shift();
        if (t.state === 'tentative') {
          if (t.misses > o.tentMisses) return;                  // candidate not seen for too long: drop
          keep.push(t);                                         // a missed frame counts as score 0 in its evidence
          return;
        }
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
    const o = this.opts;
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
    t.hist.push(d.score);
    if (t.hist.length > o.evWindow) t.hist.shift();
    t.peak = Math.max(t.peak, d.score);
    if (t.state === 'tentative') {
      const ev = t.hist.reduce((a, b) => a + b, 0) / Math.max(t.hist.length, o.evMin);
      if (d.score >= o.instantScore || (t.hits >= o.minHits && ev >= o.confirmEv && t.peak >= o.peakMin)) t.state = 'confirmed';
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
