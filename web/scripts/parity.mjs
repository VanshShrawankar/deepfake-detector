// Used by tests/test_web_parity.py: runs the site's own preprocessing and verdict code on JSON.
import { readFileSync } from "node:fs";
import { cutWindows, fileSampleRate, findProblem, mixToMono, resample } from "../lib/preprocess.ts";
import { judge } from "../lib/verdict.ts";

const { waves, rates, files, judged, length } = JSON.parse(readFileSync(0, "utf8"));
const out = {
  resampled: waves.map((channels, i) =>
    Array.from(resample(mixToMono(channels.map((c) => Float32Array.from(c))), rates[i], 16000)),
  ),
  windows: waves.map((channels) =>
    cutWindows(Float32Array.from(channels[0]), length, 16000).map((w) => ({
      samples: Array.from(w.samples),
      start: w.start,
      seconds: w.seconds,
    })),
  ),
  problems: waves.map((channels) => findProblem(Float32Array.from(channels[0]), 16000)),
  rates: files.map((path) => fileSampleRate(new Uint8Array(readFileSync(path)))),
  judged: judged.map(([score, calibration]) => judge(score, calibration)),
};
process.stdout.write(JSON.stringify(out));
