// Shared settings. Everything here is plain data so it can be unit-tested in Node.

export const INPUT_SIZE = 640;      // both YOLO26 ONNX files are exported at 640 x 640
export const PERSON_CLASS = 0;      // COCO class 0 = person; every other class is ignored

export const MODELS = {
  accurate: { url: '/models/yolo26s.onnx', bytes: 38291130, label: 'Accurate' },
  fast: { url: '/models/yolo26n.onnx', bytes: 9941957, label: 'Fast' },
};

export const DEFAULTS = {
  quality: 'accurate',   // accurate = YOLO26s (larger, finds more people correctly), fast = YOLO26n (smaller, quicker)
  confidence: 0.35,      // minimum score for a box to count as a person
  boxes: true,           // draw boxes over the video
  mirror: null,          // null = automatic (mirror front cameras and webcams)
};

// A box must be at least this tall (as a share of the frame height) to be trusted.
export const MIN_BOX_HEIGHT_FRAC = 0.02;

// If the average detection takes longer than this on the accurate model, suggest Fast mode.
export const SLOW_MS = 900;
