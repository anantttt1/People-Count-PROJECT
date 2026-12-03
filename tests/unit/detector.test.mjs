import test from 'node:test';
import assert from 'node:assert/strict';
import { letterboxParams, rgbaToCHW, parseDetections, nms, iou } from '../../public/js/detector.js';

const close = (a, b, eps = 1e-3) => assert.ok(Math.abs(a - b) <= eps, `${a} is not within ${eps} of ${b}`);

test('letterbox: 16:9 frame is scaled to fit and padded top and bottom', () => {
  const lb = letterboxParams(1280, 720, 640);
  assert.equal(lb.gain, 0.5);
  assert.deepEqual([lb.nw, lb.nh, lb.padX, lb.padY], [640, 360, 0, 140]);
});

test('letterbox: portrait phone frame is padded left and right', () => {
  const lb = letterboxParams(720, 1280, 640);
  assert.deepEqual([lb.nw, lb.nh, lb.padX, lb.padY], [360, 640, 140, 0]);
});

test('rgbaToCHW writes planar RGB scaled to 0..1', () => {
  const size = 2;
  // pixels: red, green, blue, white (alpha ignored)
  const rgba = Uint8ClampedArray.from([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]);
  const out = rgbaToCHW(rgba, size, new Float32Array(3 * 4));
  assert.deepEqual(Array.from(out.slice(0, 4)), [1, 0, 0, 1]);   // R plane
  assert.deepEqual(Array.from(out.slice(4, 8)), [0, 1, 0, 1]);   // G plane
  assert.deepEqual(Array.from(out.slice(8, 12)), [0, 0, 1, 1]);  // B plane
});

test('end-to-end output [1,N,6]: keeps persons above the score, ignores other classes, undoes the letterbox', () => {
  const lb = letterboxParams(1280, 720, 640);
  const rows = [
    [100, 160, 200, 340, 0.9, 0],   // person
    [300, 160, 400, 340, 0.2, 0],   // person but too weak
    [300, 160, 400, 340, 0.95, 2],  // car
    [500, 200, 560, 300, 0.5, 0],   // person
  ];
  const data = new Float32Array(300 * 6);
  rows.forEach((r, i) => data.set(r, i * 6));
  const dets = parseDetections(data, [1, 300, 6], lb, { minScore: 0.3 });
  assert.equal(dets.length, 2);
  // (x - padX) / gain, (y - padY) / gain
  close(dets[0].x1, 200); close(dets[0].y1, 40); close(dets[0].x2, 400); close(dets[0].y2, 400);
  close(dets[0].score, 0.9);
  close(dets[1].score, 0.5);
});

test('boxes are clipped to the frame and tiny boxes are dropped', () => {
  const lb = letterboxParams(640, 640, 640);
  const data = new Float32Array(300 * 6);
  data.set([-20, -10, 100, 200, 0.9, 0], 0);       // sticks out of the frame
  data.set([300, 300, 301, 301, 0.9, 0], 6);       // 1px speck
  data.set([400, 300, 420, 310, 0.9, 0], 12);      // 10px tall, below 5% of 640 = 32
  const dets = parseDetections(data, [1, 300, 6], lb, { minScore: 0.3, minHeightFrac: 0.05 });
  assert.equal(dets.length, 1);
  assert.equal(dets[0].x1, 0); assert.equal(dets[0].y1, 0);
});

test('raw YOLO11-style output [1,84,N]: NMS merges duplicate boxes of one person', () => {
  const lb = letterboxParams(640, 640, 640);
  const N = 100, C = 84;   // real models have 8400 anchors; anything above 84 is unambiguous
  const data = new Float32Array(C * N);
  const set = (i, cx, cy, w, h, person, car = 0) => {
    data[0 * N + i] = cx; data[1 * N + i] = cy; data[2 * N + i] = w; data[3 * N + i] = h;
    data[(4 + 0) * N + i] = person; data[(4 + 2) * N + i] = car;
  };
  set(0, 200, 300, 100, 300, 0.9);     // person A
  set(1, 204, 302, 100, 300, 0.7);     // duplicate of A
  set(2, 450, 300, 100, 300, 0.8);     // person B
  set(3, 450, 300, 100, 300, 0.1, 0.99); // a car, not a person
  const dets = parseDetections(data, [1, C, N], lb, { minScore: 0.3, iouThr: 0.5 });
  assert.equal(dets.length, 2);
  close(dets[0].score, 0.9);
});

test('raw output in the transposed layout [1,N,84] gives the same boxes', () => {
  const lb = letterboxParams(640, 640, 640);
  const N = 100, C = 84;
  const data = new Float32Array(N * C);
  data.set([200, 300, 100, 300], 0 * C); data[0 * C + 4] = 0.9;
  data.set([450, 300, 100, 300], 1 * C); data[1 * C + 4] = 0.8;
  const dets = parseDetections(data, [1, N, C], lb, { minScore: 0.3 });
  assert.equal(dets.length, 2);
});

test('unknown output shapes fail loudly', () => {
  assert.throws(() => parseDetections(new Float32Array(10), [1, 10], letterboxParams(10, 10), {}), /Unexpected model output/);
});

test('iou and nms basics', () => {
  const a = { x1: 0, y1: 0, x2: 10, y2: 10, score: 0.9 };
  const b = { x1: 5, y1: 0, x2: 15, y2: 10, score: 0.8 };
  close(iou(a, b), 1 / 3);
  assert.equal(iou(a, { x1: 20, y1: 20, x2: 30, y2: 30 }), 0);
  assert.equal(nms([b, a], 0.3).length, 1);
  assert.equal(nms([b, a], 0.5).length, 2);
});
