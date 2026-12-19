import test from 'node:test';
import assert from 'node:assert/strict';
import { Tracker } from '../../public/js/tracker.js';

// A person-shaped box (height h, width 0.4h) centred on (cx, cy).
const person = (cx, cy, score = 0.8, h = 200) => ({ x1: cx - 0.2 * h, y1: cy - h / 2, x2: cx + 0.2 * h, y2: cy + h / 2, score });
const run = (tracker, frames, dt = 150) => frames.map((dets, i) => tracker.update(dets, i * dt));

test('one person walking across the frame: count 1 on every frame and one stable id', () => {
  const t = new Tracker();
  const res = run(t, Array.from({ length: 30 }, (_, i) => [person(100 + i * 12, 300)]));
  assert.ok(res.every((r) => r.count === 1));
  assert.equal(new Set(res.map((r) => r.tracks[0].id)).size, 1);
  assert.equal(res.at(-1).peak, 1);
});

test('a moderately confident first detection needs two frames before it is counted', () => {
  const t = new Tracker();
  const res = run(t, [[person(300, 300, 0.5)], [person(302, 300, 0.5)], [person(304, 300, 0.5)]]);
  assert.deepEqual(res.map((r) => r.count), [0, 1, 1]);
});

test('a one-frame flicker of a weak box is never counted', () => {
  const t = new Tracker();
  const res = run(t, [[], [person(300, 300, 0.45)], [], [], []]);
  assert.ok(res.every((r) => r.count === 0));
});

test('after a person leaves, the count holds for 2 frames and then drops', () => {
  const t = new Tracker();
  const res = run(t, [[person(300, 300, 0.9)], [], [], [], []]);
  assert.deepEqual(res.map((r) => r.count), [1, 1, 1, 0, 0]);
});

test('short occlusion keeps the same id and the count recovers', () => {
  const t = new Tracker();
  const frames = [
    ...Array.from({ length: 8 }, () => [person(300, 300)]),
    [], [], [], [],
    ...Array.from({ length: 4 }, () => [person(300, 300)]),
  ];
  const res = run(t, frames);
  const idBefore = res[7].tracks[0].id;
  const back = res[12];
  assert.equal(back.count, 1);
  assert.equal(back.tracks[0].id, idBefore);
  assert.deepEqual(res.slice(8, 12).map((r) => r.count), [1, 1, 0, 0]);
});

test('weak detections keep an already confirmed person attached (second stage)', () => {
  const t = new Tracker({ startScore: 0.35, lowScore: 0.15 });
  const frames = [
    ...Array.from({ length: 4 }, () => [person(300, 300, 0.9)]),
    ...Array.from({ length: 6 }, () => [person(300, 300, 0.22)]),   // partly hidden: score collapses
  ];
  const res = run(t, frames);
  assert.ok(res.slice(4).every((r) => r.count === 1 && !r.tracks[0].coasting));
  assert.equal(new Set(res.map((r) => r.tracks[0].id)).size, 1);
});

test('a weak box alone cannot create a person', () => {
  const t = new Tracker();
  const res = run(t, Array.from({ length: 6 }, () => [person(300, 300, 0.25)]));
  assert.ok(res.every((r) => r.count === 0));
});

test('a fast mover that jumps a full box width between slow frames is not counted twice', () => {
  const t = new Tracker();
  const frames = [[person(100, 300)], [person(200, 300)], [person(330, 300)], [person(470, 300)], [person(600, 300)]];
  const res = run(t, frames, 400);
  assert.ok(res.every((r) => r.count === 1), res.map((r) => r.count).join());
  assert.equal(new Set(res.map((r) => r.tracks[0].id)).size, 1);
});

test('two people are counted as two, and a duplicate box of the same person is merged away', () => {
  const t = new Tracker();
  const a = person(200, 300, 0.9), b = person(500, 300, 0.9);
  assert.equal(t.update([a, b], 0).count, 2);
  const dup = { ...a, x1: a.x1 + 2, x2: a.x2 + 2, score: 0.85 };   // NMS missed a near-identical box
  assert.equal(new Tracker().update([a, dup, b], 0).count, 2);
});

test('people who stay lost are forgotten and a returning person gets a fresh id', () => {
  const t = new Tracker({ maxMisses: 3 });
  const res = run(t, [[person(300, 300, 0.9)], [], [], [], [], [], [person(300, 300, 0.9)]]);
  assert.equal(res[0].tracks[0].id, 1);
  assert.equal(res[6].count, 1);
  assert.equal(res[6].tracks[0].id, 2);
});

test('reset clears tracks, ids and the peak', () => {
  const t = new Tracker();
  run(t, [[person(100, 300, 0.9), person(400, 300, 0.9)]]);
  t.reset();
  const r = t.update([person(100, 300, 0.9)], 0);
  assert.equal(r.count, 1);
  assert.equal(r.peak, 1);
  assert.equal(r.tracks[0].id, 1);
});

test('five people standing still stay five for 40 frames with jittery boxes', () => {
  const t = new Tracker();
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 6;   // +-3 px jitter
  const xs = [100, 250, 400, 550, 700];
  const frames = Array.from({ length: 40 }, () => xs.map((x) => person(x + rnd(), 300 + rnd(), 0.8)));
  const res = run(t, frames);
  assert.ok(res.every((r) => r.count === 5));
  assert.equal(t.nextId, 6);   // no id churn
});

test('a person who stays visible at modest confidence (seated, partly hidden) is counted from evidence', () => {
  const t = new Tracker();
  // one decent frame (0.4), then weak-but-persistent frames: evidence adds up even though no frame is "sure"
  const res = run(t, [[person(300, 300, 0.4)], [person(301, 300, 0.3)], [person(300, 301, 0.3)], [person(302, 300, 0.3)], [person(300, 300, 0.3)]]);
  assert.equal(res[0].count, 0);
  assert.ok(res.slice(2).every((r) => r.count === 1), res.map((r) => r.count).join());
});

test('a persistently weak box that never rises above the peak floor is never a person', () => {
  const t = new Tracker();
  const res = run(t, Array.from({ length: 12 }, () => [person(300, 300, 0.3)]));
  assert.ok(res.every((r) => r.count === 0));
});

test('a very confident box is counted on its first frame', () => {
  const t = new Tracker();
  assert.equal(t.update([person(300, 300, 0.9)], 0).count, 1);
});

test('setConfidence moves every threshold with the slider', () => {
  const t = new Tracker();
  t.setConfidence(0.5);
  assert.equal(t.opts.peakMin, 0.5);
  assert.equal(t.opts.startScore, 0.4);
  assert.equal(t.opts.confirmEv, 0.4);
  assert.equal(t.opts.instantScore, 0.8);
  assert.equal(t.opts.lowScore, 0.27);
  t.setConfidence(0.2);
  assert.equal(t.opts.startScore, 0.15);
  assert.equal(t.opts.lowScore, 0.1);
});
