import config from "./model.json";
import { judge, mean, type Calibration, type Judged } from "./verdict";

export const SAMPLE_RATE = 16000;

/**
 * Folder with model.json and the model file. It comes from lib/model.json, where changing
 * "version" switches the site to another model. NEXT_PUBLIC_MODEL_URL replaces it for testing.
 */
export const MODEL_URL =
  process.env.NEXT_PUBLIC_MODEL_URL ||
  (config.repo && `https://huggingface.co/${config.repo}/resolve/main/${config.version}`);

/** Written by scripts/export_web_model.py. */
export type ModelInfo = {
  name: string;
  file: string;
  bytes: number;
  sha256: string;
  precision: string;
  sample_rate: number;
  clip_samples: number;
  calibration: Calibration;
  test_only: boolean;
};

export type ToWorker =
  | { type: "load"; base: string }
  | { type: "check"; base: string; id: number; wave: Float32Array };

export type ToPage =
  | { type: "download"; loaded: number; total: number }
  | { type: "starting" }
  | { type: "ready" }
  | { type: "load-failed" }
  | { type: "progress"; id: number; done: number; total: number }
  | { type: "error"; id: number; reason: "download" | "run" }
  | {
      type: "result";
      id: number;
      info: ModelInfo;
      backend: "webgpu" | "wasm";
      ms: number;
      windows: { start: number; seconds: number; score: number }[];
    };

export type Part = Judged & { start: number; seconds: number };
export type Prediction = Judged & {
  confidence: number;
  parts: Part[];
  calibration: Calibration;
  backend: "webgpu" | "wasm";
  ms: number;
  seconds: number;
  model: string;
  testOnly: boolean;
};

export type Status =
  | { step: "idle" }
  | { step: "download"; loaded: number; total: number }
  | { step: "starting" }
  | { step: "checking"; done: number; total: number };

/** An error whose message is written for the person using the site. */
export class FriendlyError extends Error {}

let worker: Worker | null = null;
let nextId = 1;
const listeners = new Set<(message: ToPage) => void>();

function send(message: ToWorker) {
  if (!worker) {
    worker = new Worker(new URL("./detector.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = ({ data }: MessageEvent<ToPage>) => listeners.forEach((hear) => hear(data));
    worker.onerror = () => {
      // The worker itself broke, for example because the browser is too old or out of memory.
      worker?.terminate();
      worker = null;
      listeners.forEach((hear) => hear({ type: "error", id: -1, reason: "run" }));
    };
  }
  worker.postMessage(message);
}

/** Tells the page how the model download is going. Returns a function that stops listening. */
export function onStatus(update: (status: Status) => void): () => void {
  const hear = (message: ToPage) => {
    if (message.type === "download") {
      update({ step: "download", loaded: message.loaded, total: message.total });
    } else if (message.type === "starting") update({ step: "starting" });
    else if (message.type === "progress") {
      update({ step: "checking", done: message.done, total: message.total });
    } else update({ step: "idle" });
  };
  listeners.add(hear);
  return () => listeners.delete(hear);
}

/** Starts the download early, while someone is still recording or listening to their clip. */
export function prepare() {
  if (MODEL_URL) send({ type: "load", base: MODEL_URL });
}

/** Scores a mono clip at SAMPLE_RATE. It stays on this device. */
export function check(wave: Float32Array): Promise<Prediction> {
  if (!MODEL_URL) {
    return Promise.reject(new FriendlyError("The detector isn't available yet. Please come back soon."));
  }
  const id = nextId++;
  return new Promise((resolve, reject) => {
    const hear = (message: ToPage) => {
      if (!("id" in message) || (message.id !== id && message.id !== -1)) return;
      if (message.type === "progress") return;
      listeners.delete(hear);
      if (message.type === "error") {
        reject(
          new FriendlyError(
            message.reason === "download"
              ? "Couldn't download the detector. Check your connection and try again."
              : "The detector couldn't run in this browser. Try a newer browser, or a computer instead of a phone.",
          ),
        );
        return;
      }
      const { info, windows, backend, ms } = message;
      const overall = judge(mean(windows.map((w) => w.score)), info.calibration);
      resolve({
        ...overall,
        confidence: Math.max(overall.fakeScore, 1 - overall.fakeScore),
        parts: windows.map((w) => ({ ...w, ...judge(w.score, info.calibration) })),
        calibration: info.calibration,
        backend,
        ms,
        seconds: wave.length / info.sample_rate,
        model: info.name,
        testOnly: info.test_only,
      });
    };
    listeners.add(hear);
    send({ type: "check", base: MODEL_URL, id, wave });
  });
}
