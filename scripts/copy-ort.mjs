// Build step (runs on Vercel after `npm install`): copies the ONNX Runtime Web files that the page
// needs from node_modules into public/vendor/ort/, so the site serves them itself (no CDN, works offline).
import { readdirSync, mkdirSync, copyFileSync, writeFileSync, existsSync, readFileSync, rmSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const pkgDir = join(root, 'node_modules', 'onnxruntime-web');
const dist = join(pkgDir, 'dist');
const out = join(root, 'public', 'vendor', 'ort');

const fail = (msg) => { console.error(`\n[copy-ort] ${msg}\n`); process.exit(1); };

if (!existsSync(dist)) fail('onnxruntime-web is not installed. Run "npm install" first.');

const files = readdirSync(dist);
const version = JSON.parse(readFileSync(join(pkgDir, 'package.json'), 'utf8')).version;

// The classic (UMD) WebAssembly-only bundle is what the AI worker loads with importScripts().
const bundle = ['ort.wasm.min.js', 'ort.min.js'].find((f) => files.includes(f));
if (!bundle) fail(`No ort.wasm.min.js / ort.min.js in onnxruntime-web ${version} (found: ${files.join(', ')}).`);

// The plain CPU WebAssembly build (the .jsep / .asyncify variants are for GPU backends; not used).
const wasm = files.filter((f) => /^ort-wasm-simd-threaded\.(mjs|wasm)$/.test(f));
if (wasm.length !== 2) fail(`Expected ort-wasm-simd-threaded.mjs and .wasm in onnxruntime-web ${version} (found: ${files.filter((f) => f.startsWith('ort-wasm')).join(', ')}).`);

rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
for (const f of [bundle, ...wasm]) copyFileSync(join(dist, f), join(out, f));
for (const lic of ['LICENSE', 'ThirdPartyNotices.txt']) {
  if (existsSync(join(pkgDir, lic))) copyFileSync(join(pkgDir, lic), join(out, `${lic}-onnxruntime-web.txt`));
}
writeFileSync(join(out, 'manifest.json'), JSON.stringify({ version, bundle, files: [bundle, ...wasm] }, null, 2));
console.log(`[copy-ort] onnxruntime-web ${version}: copied ${[bundle, ...wasm].join(', ')} -> public/vendor/ort/`);
