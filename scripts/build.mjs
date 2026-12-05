// Vercel build: 1) copy the ONNX Runtime Web files into public/vendor/ort (copy-ort.mjs)
//               2) assemble the finished website in dist/ (a copy of public/)
//               3) ALSO write the same site in Vercel's "Build Output API" layout (.vercel/output/)
// Vercel serves .vercel/output when it exists, otherwise it looks for the Output Directory (dist).
// Doing both means the deploy works either way. Everything is printed so the Vercel build log shows
// exactly where the files ended up.
import { spawnSync } from 'node:child_process';
import { cpSync, rmSync, mkdirSync, existsSync, readdirSync, statSync, readFileSync, writeFileSync, realpathSync } from 'node:fs';
import { join, dirname, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildOutputConfig } from './output-config.mjs';

const root = realpathSync(join(dirname(fileURLToPath(import.meta.url)), '..'));
const cwd = realpathSync(process.cwd());
const fail = (msg) => { console.error(`\n[build] ${msg}\n`); process.exit(1); };

// ---- where are we? (Vercel build logs are the only window into the build machine) ----
console.log(`[build] node ${process.version}, project folder ${root}`);
if (cwd !== root) console.log(`[build] working folder is ${cwd} (not the project folder), the site is written to both`);
if (process.env.VERCEL) console.log(`[build] running on Vercel (env ${process.env.VERCEL_ENV || '?'}, region ${process.env.VERCEL_REGION || '?'})`);
console.log(`[build] project folder holds: ${readdirSync(root).sort().join(' ')}`);

const ort = spawnSync(process.execPath, [join(root, 'scripts', 'copy-ort.mjs')], { stdio: 'inherit' });
if (ort.status !== 0) fail('Copying the ONNX Runtime Web files failed (see the message above).');

const src = join(root, 'public');
if (!existsSync(join(src, 'index.html'))) fail('public/index.html is missing, nothing to build.');

let vercelJson = null;
const vercelJsonPath = join(root, 'vercel.json');
if (existsSync(vercelJsonPath)) vercelJson = JSON.parse(readFileSync(vercelJsonPath, 'utf8'));
else console.log('[build] note: no vercel.json found, so no custom response headers are written.');

// ---- write the site ----
function emit(base) {
  const dist = join(base, 'dist');
  rmSync(dist, { recursive: true, force: true });
  cpSync(src, dist, { recursive: true });

  const out = join(base, '.vercel', 'output');
  rmSync(out, { recursive: true, force: true });
  mkdirSync(out, { recursive: true });
  cpSync(dist, join(out, 'static'), { recursive: true });
  writeFileSync(join(out, 'config.json'), JSON.stringify(buildOutputConfig(vercelJson), null, 2));
  return dist;
}

const bases = [...new Set([root, cwd])];
let dist = null;
for (const base of bases) {
  const d = emit(base);
  if (base === root) dist = d;
  if (!existsSync(join(d, 'index.html')) || !existsSync(join(base, '.vercel', 'output', 'static', 'index.html'))) {
    fail(`Writing the site into ${base} failed.`);
  }
}

// ---- check what was written ----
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
console.log(`[build] .vercel/output/ is ready too: static/ (same ${files} files) + config.json (${buildOutputConfig(vercelJson).routes.length - 1} header rules)`);
for (const base of bases) console.log(`[build] written: ${join(base, 'dist')} and ${join(base, '.vercel', 'output')}`);
