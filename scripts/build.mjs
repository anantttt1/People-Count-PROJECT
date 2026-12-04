// Vercel build: 1) copy the ONNX Runtime Web files into public/vendor/ort (copy-ort.mjs)
//               2) assemble the finished website in dist/ (a copy of public/), which is what Vercel serves.
// It prints what ended up in dist/ so the Vercel build log shows exactly what is being deployed.
import { spawnSync } from 'node:child_process';
import { cpSync, rmSync, existsSync, readdirSync, statSync, readFileSync } from 'node:fs';
import { join, dirname, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const fail = (msg) => { console.error(`\n[build] ${msg}\n`); process.exit(1); };

const ort = spawnSync(process.execPath, [join(root, 'scripts', 'copy-ort.mjs')], { stdio: 'inherit' });
if (ort.status !== 0) fail('Copying the ONNX Runtime Web files failed (see the message above).');

const src = join(root, 'public');
const dist = join(root, 'dist');
if (!existsSync(join(src, 'index.html'))) fail('public/index.html is missing, nothing to build.');

rmSync(dist, { recursive: true, force: true });
cpSync(src, dist, { recursive: true });

const required = ['index.html', 'sw.js', 'manifest.webmanifest', 'js/main.js', 'js/infer.worker.js', 'vendor/ort/manifest.json'];
for (const f of required) if (!existsSync(join(dist, f))) fail(`dist/${f} is missing after the build.`);
const manifest = JSON.parse(readFileSync(join(dist, 'vendor', 'ort', 'manifest.json'), 'utf8'));
for (const f of manifest.files) if (!existsSync(join(dist, 'vendor', 'ort', f))) fail(`dist/vendor/ort/${f} is missing after the build.`);
if (!readdirSync(join(dist, 'models')).some((f) => f.endsWith('.onnx'))) fail('dist/models has no .onnx model.');

let files = 0, bytes = 0;
const walk = (dir) => {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    const st = statSync(p);
    if (st.isDirectory()) walk(p);
    else { files++; bytes += st.size; if (st.size > 1e6) console.log(`[build]   ${relative(dist, p)}  ${(st.size / 1e6).toFixed(1)} MB`); }
  }
};
walk(dist);
console.log(`[build] dist/ is ready: ${files} files, ${(bytes / 1e6).toFixed(1)} MB (onnxruntime-web ${manifest.version}, bundle ${manifest.bundle})`);
