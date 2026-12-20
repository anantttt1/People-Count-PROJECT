// Shared settings. Everything here is plain data so it can be unit-tested in Node.

export const INPUT_SIZE = 640;      // both YOLO26 ONNX files are exported at 640 x 640
export const PERSON_CLASS = 0;      // COCO class 0 = person; every other class is ignored

export const MODELS = {
  accurate: { url: '/models/yolo26s.onnx', bytes: 38291130, label: 'Accurate' },
  fast: { url: '/models/yolo26n.onnx', bytes: 9941957, label: 'Fast' },
  max: { url: '/models/yolo26m.onnx', bytes: 81963157, label: 'Max' },   // largest and most accurate, needs a fast device
};

export const DEFAULTS = {
  quality: 'accurate',   // fast = YOLO26n, accurate = YOLO26s, max = YOLO26m (bigger = finds more people correctly, but slower)
  confidence: 0.35,      // minimum score for a box to count as a person
  boxes: true,           // draw boxes over the video
  mirror: null,          // null = automatic (mirror front cameras and webcams)
};

// A box must be at least this tall (as a share of the frame height) to be trusted.
export const MIN_BOX_HEIGHT_FRAC = 0.02;

// If the average detection takes longer than this (ms), suggest the next lighter mode.
export const SLOW_MS = { accurate: 900, max: 1600 };

// If the Accurate model runs faster than this (ms), the device can handle Max mode: suggest it.
export const FAST_DEVICE_MS = 280;

// If the Fast model (measured) runs faster than this (ms) on a device that started in Fast mode, Accurate mode will run fine too: suggest it.
export const FAST_TO_ACCURATE_MS = 150;
