// Tests for the two helper scripts. copy-ort.mjs is what Vercel runs after `npm install`, so it gets
// checked against a fake onnxruntime-web package with the file layout of the real one.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, copyFileSync, readFileSync, existsSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync, spawn } from 'node:child_process';

const repo = join(dirname(fileURLToPath(import.meta.url)), '..', '..');

function fakeProject(distFiles) {
  const dir = mkdtempSync(join(tmpdir(), 'sv-build-'));
  mkdirSync(join(dir, 'scripts'));
  copyFileSync(join(repo, 'scripts', 'copy-ort.mjs'), join(dir, 'scripts', 'copy-ort.mjs'));
  const pkg = join(dir, 'node_modules', 'onnxruntime-web');
  mkdirSync(join(pkg, 'dist'), { recursive: true });
  writeFileSync(join(pkg, 'package.json'), JSON.stringify({ name: 'onnxruntime-web', version: '1.22.0' }));
  writeFileSync(join(pkg, 'LICENSE'), 'MIT');
  for (const f of distFiles) writeFileSync(join(pkg, 'dist', f), `// ${f}`);
  return dir;
}
const run = (dir) => spawnSync(process.execPath, [join(dir, 'scripts', 'copy-ort.mjs')], { encoding: 'utf8' });

const REAL_LAYOUT = [
  'ort.all.min.js', 'ort.min.js', 'ort.wasm.min.js', 'ort.webgpu.min.js', 'ort.webgl.min.js', 'ort.node.min.mjs',
  'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.jsep.wasm',
  'ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm', 'ort.min.js.map',
];

test('copy-ort copies only the CPU WebAssembly runtime and writes a manifest', () => {
  const dir = fakeProject(REAL_LAYOUT);
  const r = run(dir);
  assert.equal(r.status, 0, r.stderr);
  const out = join(dir, 'public', 'vendor', 'ort');
  assert.deepEqual(readdirSync(out).sort(), [
    'LICENSE-onnxruntime-web.txt', 'manifest.json', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm', 'ort.wasm.min.js',
  ]);
  const m = JSON.parse(readFileSync(join(out, 'manifest.json'), 'utf8'));
  assert.equal(m.bundle, 'ort.wasm.min.js');
  assert.equal(m.version, '1.22.0');
});

test('copy-ort falls back to ort.min.js when there is no ort.wasm.min.js', () => {
  const dir = fakeProject(['ort.min.js', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']);
  assert.equal(run(dir).status, 0);
  assert.equal(JSON.parse(readFileSync(join(dir, 'public', 'vendor', 'ort', 'manifest.json'), 'utf8')).bundle, 'ort.min.js');
});

test('copy-ort fails loudly (so the Vercel build fails, not the site) when files are missing', () => {
  let r = run(fakeProject(['ort.wasm.min.js']));
  assert.equal(r.status, 1);
  assert.match(r.stderr, /Expected ort-wasm-simd-threaded\.mjs and \.wasm/);

  r = run(fakeProject(['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']));
  assert.equal(r.status, 1);
  assert.match(r.stderr, /No ort\.wasm\.min\.js/);

  const empty = mkdtempSync(join(tmpdir(), 'sv-build-'));
  mkdirSync(join(empty, 'scripts'));
  copyFileSync(join(repo, 'scripts', 'copy-ort.mjs'), join(empty, 'scripts', 'copy-ort.mjs'));
  r = run(empty);
  assert.equal(r.status, 1);
  assert.match(r.stderr, /Run "npm install" first/);
});

test('dev server sends the isolation headers, serves files and refuses path traversal', async () => {
  const port = 39000 + Math.floor(Math.random() * 500);
  const child = spawn(process.execPath, [join(repo, 'scripts', 'dev-server.mjs')], { env: { ...process.env, PORT: String(port) }, stdio: ['ignore', 'pipe', 'inherit'] });
  try {
    await new Promise((resolve, reject) => {
      child.stdout.on('data', (d) => String(d).includes('localhost') && resolve());
      child.on('exit', () => reject(new Error('dev server exited')));
      setTimeout(() => reject(new Error('dev server did not start')), 8000);
    });
    const base = `http://127.0.0.1:${port}`;
    const home = await fetch(`${base}/`);
    assert.equal(home.status, 200);
    assert.match(home.headers.get('content-type'), /text\/html/);
    assert.equal(home.headers.get('cross-origin-opener-policy'), 'same-origin');
    assert.equal(home.headers.get('cross-origin-embedder-policy'), 'require-corp');
    assert.match(await home.text(), /People Counter/);

    const js = await fetch(`${base}/js/main.js`);
    assert.match(js.headers.get('content-type'), /javascript/);
    assert.equal((await fetch(`${base}/models/yolo26n.onnx`, { method: 'HEAD' })).headers.get('content-length'), '9941957');
    assert.equal((await fetch(`${base}/nope.txt`)).status, 404);
    // raw request so the client cannot normalise the dots away
    const raw = await new Promise((resolve) => {
      import('node:net').then(({ createConnection }) => {
        const s = createConnection(port, '127.0.0.1', () => s.write('GET /%2e%2e/package.json HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n'));
        let buf = ''; s.on('data', (d) => (buf += d)); s.on('close', () => resolve(buf));
      });
    });
    assert.match(raw.split('\r\n')[0], /HTTP\/1\.1 (403|404)/);
    assert.ok(!raw.includes('smart-vision-ai-people-counter'));
  } finally {
    child.kill();
  }
});
