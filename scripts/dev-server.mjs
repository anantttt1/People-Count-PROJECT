// Tiny local web server for development: `npm run build && npm start`, then open http://localhost:3000
// Sends the same cross-origin-isolation headers as vercel.json (needed for multi-threaded WebAssembly).
import { createServer } from 'node:http';
import { createReadStream, statSync } from 'node:fs';
import { join, extname, normalize, sep, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..', 'public');
const port = Number(process.env.PORT) || 3000;
const types = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.webmanifest': 'application/manifest+json',
  '.svg': 'image/svg+xml', '.png': 'image/png', '.woff2': 'font/woff2', '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream', '.txt': 'text/plain; charset=utf-8',
};

createServer((req, res) => {
  const url = new URL(req.url, 'http://localhost');
  let rel = normalize(decodeURIComponent(url.pathname));
  if (rel.endsWith(sep) || rel === '.') rel = join(rel, 'index.html');
  let path = join(root, rel);
  if (!path.startsWith(root)) { res.writeHead(403).end('Forbidden'); return; }
  let stat;
  try {
    stat = statSync(path);
    if (stat.isDirectory()) { path = join(path, 'index.html'); stat = statSync(path); }
  } catch { res.writeHead(404).end('Not found'); return; }
  res.writeHead(200, {
    'Content-Type': types[extname(path)] || 'application/octet-stream',
    'Content-Length': stat.size,
    'Cache-Control': 'no-cache',
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Cross-Origin-Embedder-Policy': 'require-corp',
    'X-Content-Type-Options': 'nosniff',
  });
  createReadStream(path).pipe(res);
}).listen(port, () => console.log(`People Counter -> http://localhost:${port}  (Ctrl+C to stop)`));
