// Turns the response headers in vercel.json into a Vercel "Build Output API" config.json (version 3).
// When a build writes .vercel/output/, Vercel uses that config for routing instead of vercel.json,
// so the isolation headers, caching and the manifest content type are carried over here.

/** vercel.json "source" patterns (/(.*) , /models/(.*) , /sw.js) -> anchored regular expressions. */
export function sourceToRegex(source) {
  const escape = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return `^${source.split('(.*)').map(escape).join('(.*)')}$`;
}

export function buildOutputConfig(vercelJson) {
  const routes = [];
  for (const rule of (vercelJson && vercelJson.headers) || []) {
    const headers = {};
    for (const h of rule.headers) headers[h.key] = h.value;
    routes.push({ src: sourceToRegex(rule.source), headers, continue: true });
  }
  routes.push({ handle: 'filesystem' });   // after the headers: serve the files in static/
  return {
    version: 3,
    routes,
    overrides: { 'manifest.webmanifest': { contentType: 'application/manifest+json' } },
  };
}
