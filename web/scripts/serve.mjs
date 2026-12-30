// Serves the finished site from out/ with the headers in vercel.json, to test it as visitors get it.
// Usage: npm run build && npm run preview
import { createReadStream, existsSync, readFileSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize } from "node:path";
import { createGzip } from "node:zlib";

const PORT = Number(process.env.PORT ?? 3100);
const TYPES = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript",
  ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml", ".txt": "text/plain",
  ".wasm": "application/wasm", ".wav": "audio/wav", ".woff2": "font/woff2", ".png": "image/png",
};
const rules = JSON.parse(readFileSync("vercel.json", "utf8")).headers.map(({ source, headers }) => ({
  pattern: new RegExp(`^${source}$`),
  headers,
}));

createServer((request, response) => {
  const path = normalize(decodeURIComponent(new URL(request.url, "http://x").pathname));
  const file = [path, `${path}.html`, join(path, "index.html")]
    .map((p) => join("out", p))
    .find((p) => existsSync(p) && statSync(p).isFile());
  for (const { pattern, headers } of rules) {
    if (pattern.test(path)) for (const { key, value } of headers) response.setHeader(key, value);
  }
  const type = TYPES[extname(file ?? ".html")] ?? "application/octet-stream";
  const zip = /text|json|svg|wasm/.test(type) && /gzip/.test(request.headers["accept-encoding"] ?? "");
  response.writeHead(file ? 200 : 404, { "Content-Type": type, ...(zip && { "Content-Encoding": "gzip" }) });
  const body = createReadStream(file ?? "out/404.html");
  (zip ? body.pipe(createGzip()) : body).pipe(response);
}).listen(PORT, () => console.log(`http://localhost:${PORT}`));
