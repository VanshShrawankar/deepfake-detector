// Puts ONNX Runtime's engine next to the site, so nothing is loaded from another company's server.
import { copyFileSync, mkdirSync } from "node:fs";

const files = ["ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm"];
mkdirSync("public/ort", { recursive: true });
for (const file of files) copyFileSync(`node_modules/onnxruntime-web/dist/${file}`, `public/ort/${file}`);
