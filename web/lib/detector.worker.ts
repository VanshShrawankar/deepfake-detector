/// <reference lib="webworker" />
/** Downloads the model once, then scores windows of audio. Runs off the main thread. */
import * as ort from "onnxruntime-web/webgpu";
import { cutWindows } from "./preprocess";
import type { ModelInfo, ToPage, ToWorker } from "./detector";

const CACHE = "deepfake-detector-model";
const post = (message: ToPage) => self.postMessage(message);

ort.env.wasm.wasmPaths = "/ort/"; // served by this site, copied by scripts/copy-ort.mjs
ort.env.logLevel = "error";

type Loaded = { session: ort.InferenceSession; info: ModelInfo; backend: "webgpu" | "wasm" };
let loading: Promise<Loaded> | null = null;

async function openCache(): Promise<Cache | null> {
  return caches.open(CACHE).catch(() => null); // refused in some private windows
}

async function getInfo(base: string, cache: Cache | null): Promise<ModelInfo> {
  const url = `${base}/model.json`;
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

async function getModel(base: string, info: ModelInfo, cache: Cache | null) {
  const url = `${base}/${info.file}?sha256=${info.sha256}`;
  const saved = await cache?.match(url);
  if (saved) {
    const bytes = new Uint8Array(await saved.arrayBuffer());
    if (bytes.length === info.bytes) return bytes;
  }
  const response = await fetch(url);
  if (!response.ok || !response.body) throw new Error(`model: ${response.status}`);
  const bytes = new Uint8Array(info.bytes);
  let loaded = 0;
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.length > info.bytes) throw new Error("model: larger than expected");
    bytes.set(value, loaded);
    loaded += value.length;
    post({ type: "download", loaded, total: info.bytes });
  }
  if (loaded !== info.bytes || !(await hasChecksum(bytes, info.sha256))) {
    throw new Error("model: damaged download");
  }
  if (cache) {
    try {
      for (const old of await cache.keys()) {
        if (!old.url.startsWith(`${base}/`)) await cache.delete(old); // an earlier version
      }
      await cache.put(url, new Response(bytes));
    } catch {
      // No room to keep it. It is downloaded again next time.
    }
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

async function load(base: string): Promise<Loaded> {
  const cache = await openCache();
  const info = await getInfo(base, cache);
  const bytes = await getModel(base, info, cache);
  post({ type: "starting" });
  return { ...(await start(bytes, info)), info };
}

let queue: Promise<void> = Promise.resolve();

self.onmessage = ({ data }: MessageEvent<ToWorker>) => {
  loading ??= load(data.base).catch((error) => {
    loading = null; // so the next try starts again
    throw error;
  });
  const model = loading;
  if (data.type === "load") {
    model.then(
      () => post({ type: "ready" }),
      () => post({ type: "load-failed" }),
    );
    return;
  }
  const { id, wave } = data;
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
      post({
        type: "result",
        id,
        info,
        backend,
        ms: performance.now() - started,
        windows: windows.map(({ start, seconds }, i) => ({ start, seconds, score: scores[i] })),
      });
    } catch (error) {
      console.error(error);
      post({ type: "error", id, reason: "run" });
    }
  });
};
