/// <reference lib="webworker" />
/** Downloads the model once, then scores windows of audio. Runs off the main thread. */
import * as ort from "onnxruntime-web/webgpu";
import { cutWindows } from "./preprocess";
import type { ModelInfo, Scored, ToPage, ToWorker } from "./detector";

const CACHE = "deepfake-detector-model";
const FOLDER = "/model"; // filled by scripts/fetch-model.mjs
type SiteModel = ModelInfo & { parts: { file: string; bytes: number }[] };
const post = (message: ToPage) => self.postMessage(message);

ort.env.wasm.wasmPaths = "/ort/"; // served by this site, copied by scripts/copy-ort.mjs
ort.env.logLevel = "error";

type Loaded = { session: ort.InferenceSession; info: ModelInfo; backend: "webgpu" | "wasm" };
let loading: Promise<Loaded> | null = null;

async function openCache(): Promise<Cache | null> {
  return caches.open(CACHE).catch(() => null); // refused in some private windows
}

async function getInfo(cache: Cache | null): Promise<SiteModel> {
  const url = `${FOLDER}/model.json`;
  try {
    const response = await fetch(url, { cache: "no-cache" });
    if (!response.ok) throw new Error(`model.json: ${response.status}`);
    await cache?.put(url, response.clone()).catch(() => {});
    return await response.json();
  } catch (error) {
    const saved = await cache?.match(url); // offline, but used before
    if (saved) return saved.json();
    throw error;
  }
}

async function hasChecksum(bytes: Uint8Array<ArrayBuffer>, expected: string): Promise<boolean> {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("") === expected;
}

/** Downloads one piece into its place. Tries again if the connection drops. */
async function getPart(file: string, into: Uint8Array, progress: (loaded: number) => void) {
  for (let attempt = 1; ; attempt++) {
    try {
      const response = await fetch(`${FOLDER}/${file}`);
      if (!response.ok || !response.body) throw new Error(`${file}: ${response.status}`);
      const reader = response.body.getReader();
      let loaded = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (loaded + value.length > into.length) throw new Error(`${file}: larger than expected`);
        into.set(value, loaded);
        loaded += value.length;
        progress(loaded);
      }
      if (loaded !== into.length) throw new Error(`${file}: incomplete`);
      return;
    } catch (error) {
      if (attempt === 4) throw error;
      await new Promise((resolve) => setTimeout(resolve, attempt * 1000));
    }
  }
}

/** Every piece is kept as soon as it is complete, so an interrupted download carries on later. */
async function getModel(info: SiteModel, cache: Cache | null) {
  const urls = info.parts.map((part) => `${FOLDER}/${part.file}`);
  for (const old of (await cache?.keys()) ?? []) {
    const path = new URL(old.url).pathname;
    if (path !== `${FOLDER}/model.json` && !urls.includes(path)) await cache?.delete(old); // an earlier version
  }
  const bytes = new Uint8Array(info.bytes);
  let start = 0;
  for (const [i, part] of info.parts.entries()) {
    const into = bytes.subarray(start, start + part.bytes);
    const saved = await cache?.match(urls[i]).then((found) => found?.arrayBuffer());
    if (saved?.byteLength === part.bytes) {
      into.set(new Uint8Array(saved));
    } else {
      await getPart(part.file, into, (loaded) =>
        post({ type: "download", loaded: start + loaded, total: info.bytes }),
      );
      // Without room to keep it, it is downloaded again next time.
      await cache?.put(urls[i], new Response(into.slice())).catch(() => {});
    }
    start += part.bytes;
  }
  if (!(await hasChecksum(bytes, info.sha256))) {
    for (const url of urls) await cache?.delete(url);
    throw new Error("model: damaged download");
  }
  return bytes;
}

async function start(bytes: Uint8Array, info: ModelInfo): Promise<Omit<Loaded, "info">> {
  const silence = new Float32Array(info.clip_samples).fill(0.01);
  const gpu = (navigator as { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  if (gpu && (await gpu.requestAdapter().catch(() => null))) {
    try {
      const session = await ort.InferenceSession.create(bytes, { executionProviders: ["webgpu"], logSeverityLevel: 3 });
      const score = await run(session, silence); // some graphics chips fail only when used
      if (Number.isFinite(score)) return { session, backend: "webgpu" };
    } catch (error) {
      console.warn("WebGPU didn't work, using the processor instead.", error);
    }
  }
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], logSeverityLevel: 3 });
  return { session, backend: "wasm" };
}

async function run(session: ort.InferenceSession, samples: Float32Array): Promise<number> {
  const { score } = await session.run({
    audio: new ort.Tensor("float32", samples, [1, samples.length]),
  });
  return Number((await score.getData())[0]);
}

async function load(): Promise<Loaded> {
  const cache = await openCache();
  const info = await getInfo(cache);
  const bytes = await getModel(info, cache);
  post({ type: "starting" });
  return { ...(await start(bytes, info)), info };
}

const SLOW_DETAIL_MS = 20_000;
const BATCH_MS = 150;

/** Scores overlapping windows, one second apart, until another clip arrives. */
async function addDetail(id: number, wave: Float32Array, loaded: Loaded, msPerWindow: number) {
  const { session, info } = loaded;
  const length = info.clip_samples;
  const all: number[] = [];
  for (let start = info.sample_rate; start + length <= wave.length; start += info.sample_rate) {
    all.push(start);
  }
  // On a slow device every second window is enough for a rough picture.
  const starts = all.filter((_, i) => all.length * msPerWindow < SLOW_DETAIL_MS || i % 2 === 0);
  let ready: Scored[] = [];
  let sent = performance.now();
  for (const start of starts) {
    if (id !== newest) return;
    const score = await run(session, wave.slice(start, start + length));
    if (!Number.isFinite(score)) break;
    ready.push({ start: start / info.sample_rate, seconds: length / info.sample_rate, score });
    if (performance.now() - sent > BATCH_MS) {
      post({ type: "detail", id, windows: ready, finished: false });
      ready = [];
      sent = performance.now();
    }
  }
  post({ type: "detail", id, windows: ready, finished: true });
}

let queue: Promise<void> = Promise.resolve();
let newest = 0;

self.onmessage = ({ data }: MessageEvent<ToWorker>) => {
  loading ??= load().catch((error) => {
    loading = null; // so the next try starts again
    throw error;
  });
  const model = loading;
  const { id, wave } = data;
  newest = id;
  queue = queue.then(async () => {
    let loaded: Loaded;
    try {
      loaded = await model;
    } catch (error) {
      console.error(error);
      return post({ type: "error", id, reason: "download" });
    }
    try {
      const { session, info, backend } = loaded;
      const started = performance.now();
      const windows = cutWindows(wave, info.clip_samples, info.sample_rate);
      const scores: number[] = [];
      for (const window of windows) {
        post({ type: "progress", id, done: scores.length, total: windows.length });
        scores.push(await run(session, window.samples));
      }
      if (!scores.every(Number.isFinite)) throw new Error("The model returned no number");
      const ms = performance.now() - started;
      post({
        type: "result",
        id,
        info,
        backend,
        ms,
        windows: windows.map(({ start, seconds }, i) => ({ start, seconds, score: scores[i] })),
      });
      await addDetail(id, wave, loaded, ms / windows.length).catch(console.error);
    } catch (error) {
      console.error(error);
      post({ type: "error", id, reason: "run" });
    }
  });
};
