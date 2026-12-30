// Runs before every build. Downloads the sample clips listed in data/samples.json from this
// project's GitHub Releases, so that no audio is kept in git.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";

const { repo } = JSON.parse(readFileSync("lib/model.json", "utf8"));
const { release, clips } = JSON.parse(readFileSync("data/samples.json", "utf8"));
const good = (data, clip) => createHash("sha256").update(data).digest("hex") === clip.sha256;

async function download(clip) {
  const url = `https://github.com/${repo}/releases/download/${release}/${clip.file}`;
  for (let attempt = 1; ; attempt++) {
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`${url} answered ${response.status}`);
      const data = Buffer.from(await response.arrayBuffer());
      if (!good(data, clip)) throw new Error(`${clip.file} is damaged`);
      return data;
    } catch (error) {
      if (attempt === 4) throw error;
      await new Promise((resolve) => setTimeout(resolve, attempt * 2000));
    }
  }
}

mkdirSync("public/samples", { recursive: true });
await Promise.all(
  clips.map(async (clip) => {
    const path = `public/samples/${clip.file}`;
    if (!existsSync(path) || !good(readFileSync(path), clip)) writeFileSync(path, await download(clip));
  }),
);
console.log(`${clips.length} sample clips are in public/samples`);
