// Runs before every build. Downloads the model named in lib/model.json from this project's GitHub
// Releases, checks it, and puts it in public/model in pieces, so visitors get it from the site
// itself. (Browsers may not read GitHub Releases directly: they send no CORS header.)
// MODEL_DIR=<folder from scripts/export_web_model.py> uses a local export instead.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const PART_BYTES = 16 * 1024 * 1024;
const OUT = "public/model";
const { repo, version } = JSON.parse(readFileSync("lib/model.json", "utf8"));
const local = process.env.MODEL_DIR;

async function read(name) {
  if (local) return readFileSync(join(local, name));
  const url = `https://github.com/${repo}/releases/download/model-${version}/${name}`;
  for (let attempt = 1; ; attempt++) {
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`${url} answered ${response.status}`);
      return Buffer.from(await response.arrayBuffer());
    } catch (error) {
      if (attempt === 4) throw error;
      await new Promise((resolve) => setTimeout(resolve, attempt * 2000));
    }
  }
}

const info = JSON.parse(await read("model.json"));
const saved = join(OUT, "model.json");
if (existsSync(saved) && JSON.parse(readFileSync(saved, "utf8")).sha256 === info.sha256) {
  console.log(`Model ${info.name} is already in ${OUT}`);
} else {
  const model = await read(info.file);
  const sha256 = createHash("sha256").update(model).digest("hex");
  if (model.length !== info.bytes || sha256 !== info.sha256) throw new Error("The model file is damaged");
  rmSync(OUT, { recursive: true, force: true });
  const folder = sha256.slice(0, 16); // a new model gets new addresses, so nothing old is reused
  mkdirSync(join(OUT, folder), { recursive: true });
  const parts = [];
  for (let start = 0; start < model.length; start += PART_BYTES) {
    const part = model.subarray(start, start + PART_BYTES);
    const file = `${folder}/${String(parts.length).padStart(2, "0")}.bin`;
    writeFileSync(join(OUT, file), part);
    parts.push({ file, bytes: part.length });
  }
  writeFileSync(saved, JSON.stringify({ ...info, parts })); // last: marks it complete
  console.log(`Model ${info.name}: ${parts.length} pieces, ${(model.length / 1e6).toFixed(0)} MB`);
}
