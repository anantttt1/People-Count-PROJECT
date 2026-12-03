/* AI worker: runs ONNX Runtime Web off the main thread so the page and video never stall.
   Classic worker on purpose: the ONNX Runtime bundle is loaded with importScripts().
   Messages in : { type: 'init', model, runtimeUrl, wasmPaths, threads } | { type: 'run', id, buffer }
   Messages out: { type: 'ready', ... } | { type: 'result', id, data, dims, ms, recycle } | { type: 'error', id?, message } */
/* global ort */

const SIZE = 640;
let session = null;
let inputName = 'images';
let outputName = 'output0';

self.onmessage = async (event) => {
  const m = event.data;
  try {
    if (m.type === 'init') {
      importScripts(m.runtimeUrl);
      ort.env.logLevel = 'error';
      ort.env.wasm.wasmPaths = m.wasmPaths;
      ort.env.wasm.numThreads = m.threads;
      session = await ort.InferenceSession.create(m.model, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      inputName = session.inputNames[0];
      outputName = session.outputNames[0];

      // Warm-up run: compiles kernels now (not on the first camera frame) and proves the model works.
      const t0 = performance.now();
      const dummy = new ort.Tensor('float32', new Float32Array(3 * SIZE * SIZE).fill(0.447), [1, 3, SIZE, SIZE]);
      const out = await session.run({ [inputName]: dummy });
      postMessage({
        type: 'ready',
        runtime: (ort.env.versions && ort.env.versions.web) || 'unknown',
        threads: ort.env.wasm.numThreads,
        isolated: self.crossOriginIsolated === true,
        warmupMs: Math.round(performance.now() - t0),
        outputDims: Array.from(out[outputName].dims),
      });
    } else if (m.type === 'run') {
      const t0 = performance.now();
      const input = new ort.Tensor('float32', new Float32Array(m.buffer), [1, 3, SIZE, SIZE]);
      const out = await session.run({ [inputName]: input });
      const o = out[outputName];
      const copy = Float32Array.from(o.data);   // detach from the runtime's own memory
      postMessage(
        { type: 'result', id: m.id, dims: Array.from(o.dims), data: copy.buffer, recycle: m.buffer, ms: performance.now() - t0 },
        [copy.buffer, m.buffer],
      );
    }
  } catch (err) {
    postMessage({ type: 'error', id: m.id, message: String((err && err.message) || err) });
  }
};
