// Main-thread side of the AI engine: downloads the model (with progress), starts the worker and
// sends it camera frames. All inference happens in infer.worker.js.

import { INPUT_SIZE } from './config.js';

export async function fetchModel(url, expectedBytes, onProgress, signal) {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`Could not download the AI model (HTTP ${res.status}).`);
  const total = expectedBytes || Number(res.headers.get('content-length')) || 0;
  if (!res.body || !res.body.getReader) {
    const whole = new Uint8Array(await res.arrayBuffer());
    if (onProgress) onProgress(1);
    return whole;
  }
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (onProgress && total) onProgress(Math.min(1, got / total));
  }
  const out = new Uint8Array(got);
  let offset = 0;
  for (const c of chunks) { out.set(c, offset); offset += c.length; }
  return out;
}

function pickThreads() {
  // Several threads need cross-origin isolation (vercel.json sets the headers). Otherwise one thread.
  if (!self.crossOriginIsolated) return 1;
  return Math.max(1, Math.min(4, Math.floor((navigator.hardwareConcurrency || 2) / 2)));
}

export class Engine {
  constructor() {
    this.worker = null;
    this.ready = false;
    this.info = null;
    this.pending = new Map();
    this.nextId = 1;
    this.loadId = 0;
    this.abort = null;
    this.spare = null;
    this.initWait = null;
  }

  /** Download `model` ({url, bytes}) and start the AI. Resolves with info about the runtime. */
  async load(model, { onProgress } = {}) {
    this.dispose();
    const myId = ++this.loadId;
    this.abort = new AbortController();
    const superseded = () => myId !== this.loadId;

    const bytes = await fetchModel(model.url, model.bytes, onProgress, this.abort.signal);
    if (superseded()) throw new Error('superseded');

    let manifest;
    try {
      const res = await fetch('/vendor/ort/manifest.json', { cache: 'no-cache' });
      if (!res.ok) throw new Error(String(res.status));
      manifest = await res.json();
    } catch {
      throw new Error('The AI runtime files are missing from this site. Run "npm run build" (Vercel does this automatically).');
    }
    if (superseded()) throw new Error('superseded');

    // Several threads are faster, but if the browser cannot start them the AI retries with one thread.
    const threads = pickThreads();
    let info;
    try {
      info = await this.startWorker(bytes, manifest, threads, threads === 1);
    } catch (err) {
      if (threads === 1 || superseded()) throw err;
      info = await this.startWorker(bytes, manifest, 1, true);
      info.fellBack = String((err && err.message) || err);
    }
    if (superseded()) throw new Error('superseded');
    if (!(info.outputDims.length === 3 && (info.outputDims[2] === 6 || info.outputDims[1] > 4))) {
      throw new Error(`The model has an unexpected output shape [${info.outputDims.join(', ')}].`);
    }
    this.info = info;
    this.ready = true;
    return info;
  }

  /** Starts a worker and resolves when the model has loaded and passed a warm-up run. */
  startWorker(bytes, manifest, threads, transfer) {
    if (this.worker) this.worker.terminate();
    const worker = new Worker('/js/infer.worker.js');
    this.worker = worker;
    const ready = new Promise((resolve, reject) => { this.initWait = { resolve, reject }; });
    worker.onmessage = (e) => this.onMessage(e.data);
    worker.onerror = (e) => this.fail(new Error(e.message || 'The AI worker could not start.'));
    worker.postMessage({
      type: 'init',
      model: bytes,
      runtimeUrl: new URL(`/vendor/ort/${manifest.bundle}`, location.origin).href,
      wasmPaths: new URL('/vendor/ort/', location.origin).href,
      threads,
    }, transfer ? [bytes.buffer] : []);   // not transferred when a retry may still need the bytes
    return ready;
  }

  /** A reusable input buffer (the worker hands the previous one back after every frame). */
  takeBuffer() {
    const b = this.spare;
    this.spare = null;
    return b || new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  }

  /** Sends one preprocessed frame. The buffer is transferred to the worker. */
  infer(buffer) {
    if (!this.ready || !this.worker) return Promise.reject(new Error('The AI is not ready yet.'));
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: 'run', id, buffer: buffer.buffer }, [buffer.buffer]);
    });
  }

  onMessage(m) {
    if (m.type === 'ready') {
      if (this.initWait) this.initWait.resolve(m);
    } else if (m.type === 'result') {
      const p = this.pending.get(m.id);
      this.pending.delete(m.id);
      this.spare = new Float32Array(m.recycle);
      if (p) p.resolve({ data: new Float32Array(m.data), dims: m.dims, ms: m.ms });
    } else if (m.type === 'error') {
      if (m.id != null) {
        const p = this.pending.get(m.id);
        this.pending.delete(m.id);
        if (p) p.reject(new Error(m.message));
      } else if (this.initWait) {
        this.initWait.reject(new Error(m.message));
      }
    }
  }

  fail(err) {
    if (this.initWait) this.initWait.reject(err);
    for (const p of this.pending.values()) p.reject(err);
    this.pending.clear();
    this.ready = false;
  }

  dispose() {
    this.loadId++;
    if (this.abort) this.abort.abort();
    this.abort = null;
    if (this.worker) this.worker.terminate();
    this.worker = null;
    this.ready = false;
    this.info = null;
    this.spare = null;
    for (const p of this.pending.values()) p.reject(new Error('superseded'));
    this.pending.clear();
  }
}
