// Tests for the two helper scripts. copy-ort.mjs is what Vercel runs after `npm install`, so it gets
// checked against a fake onnxruntime-web package with the file layout of the real one.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, copyFileSync, readFileSync, existsSync, readdirSync, rmSync } from 'node:fs';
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

function buildProject() {
  const dir = fakeProject(['ort.wasm.min.js', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']);
  for (const f of ['build.mjs', 'output-config.mjs']) copyFileSync(join(repo, 'scripts', f), join(dir, 'scripts', f));
  copyFileSync(join(repo, 'vercel.json'), join(dir, 'vercel.json'));
  const put = (rel, text = 'x') => { const f = join(dir, 'public', rel); mkdirSync(dirname(f), { recursive: true }); writeFileSync(f, text); };
  for (const f of ['index.html', 'sw.js', 'manifest.webmanifest', 'js/main.js', 'js/infer.worker.js', 'models/yolo26n.onnx']) put(f);
  const build = (cwd = dir) => spawnSync(process.execPath, [join(dir, 'scripts', 'build.mjs')], { encoding: 'utf8', cwd });
  return { dir, build };
}

const SITE_FILES = ['index.html', 'models/yolo26n.onnx', 'vendor/ort/ort.wasm.min.js', 'vendor/ort/ort-wasm-simd-threaded.wasm', 'vendor/ort/manifest.json'];

test('build assembles dist/ from public/ plus the runtime, and fails loudly when something is missing', () => {
  const { dir, build } = buildProject();

  let r = build();
  assert.equal(r.status, 0, r.stderr + r.stdout);
  assert.match(r.stdout, /dist\/ is ready/);
  for (const f of SITE_FILES) assert.ok(existsSync(join(dir, 'dist', f)), `dist/${f}`);

  rmSync(join(dir, 'public', 'models', 'yolo26n.onnx'));
  r = build();
  assert.equal(r.status, 1);
  assert.match(r.stderr, /no \.onnx model/);

  rmSync(join(dir, 'public', 'index.html'));
  r = build();
  assert.equal(r.status, 1);
  assert.match(r.stderr, /public\/index\.html is missing/);
});

test('build also writes the Vercel Build Output API layout (.vercel/output) with the same headers as vercel.json', () => {
  const { dir, build } = buildProject();
  const r = build();
  assert.equal(r.status, 0, r.stderr + r.stdout);
  assert.match(r.stdout, /\.vercel\/output\/ is ready too/);

  const out = join(dir, '.vercel', 'output');
  for (const f of SITE_FILES) assert.ok(existsSync(join(out, 'static', f)), `.vercel/output/static/${f}`);
  const config = JSON.parse(readFileSync(join(out, 'config.json'), 'utf8'));
  assert.equal(config.version, 3);
  assert.deepEqual(config.routes.at(-1), { handle: 'filesystem' });

  const headerAt = (path) => {
    const merged = {};
    for (const route of config.routes) {
      if (route.src && new RegExp(route.src).test(path)) Object.assign(merged, route.headers);
    }
    return merged;
  };
  const home = headerAt('/');
  assert.equal(home['Cross-Origin-Opener-Policy'], 'same-origin');
  assert.equal(home['Cross-Origin-Embedder-Policy'], 'require-corp');
  assert.match(home['Permissions-Policy'], /camera=\(self\)/);
  assert.equal(headerAt('/models/yolo26s.onnx')['Cache-Control'], 'public, max-age=31536000, immutable');
  assert.equal(headerAt('/vendor/ort/ort-wasm-simd-threaded.wasm')['Cache-Control'], 'public, max-age=31536000, immutable');
  assert.equal(headerAt('/sw.js')['Service-Worker-Allowed'], '/');
  assert.equal(headerAt('/sw.js')['Cache-Control'], 'no-cache');
  assert.equal(headerAt('/manifest.webmanifest')['Content-Type'], 'application/manifest+json');
  assert.equal(headerAt('/swxjs')['Service-Worker-Allowed'], undefined);   // the dot in sw.js is escaped
});

test('every header in vercel.json reaches the Build Output API config', async () => {
  const { buildOutputConfig, sourceToRegex } = await import('../../scripts/output-config.mjs');
  const vercel = JSON.parse(readFileSync(join(repo, 'vercel.json'), 'utf8'));
  const config = buildOutputConfig(vercel);
  assert.equal(config.routes.filter((r) => r.src).length, vercel.headers.length);
  vercel.headers.forEach((rule, i) => {
    const route = config.routes[i];
    assert.equal(route.continue, true);
    for (const h of rule.headers) assert.equal(route.headers[h.key], h.value);
  });
  assert.equal(sourceToRegex('/(.*)'), '^/(.*)$');
  assert.equal(sourceToRegex('/sw.js'), '^/sw\\.js$');
  assert.deepEqual(buildOutputConfig(null).routes, [{ handle: 'filesystem' }]);   // no vercel.json: still valid
});

test('build writes the site next to the script AND into the folder it was started from', () => {
  const { dir, build } = buildProject();
  const elsewhere = mkdtempSync(join(tmpdir(), 'sv-cwd-'));
  const r = build(elsewhere);
  assert.equal(r.status, 0, r.stderr + r.stdout);
  for (const base of [dir, elsewhere]) {
    for (const f of SITE_FILES) assert.ok(existsSync(join(base, 'dist', f)), `${base}/dist/${f}`);
    assert.ok(existsSync(join(base, '.vercel', 'output', 'config.json')), `${base}/.vercel/output/config.json`);
  }
  assert.match(r.stdout, /working folder is/);
});
