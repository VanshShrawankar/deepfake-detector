import { judge, mean, type Calibration, type Judged } from "./verdict";

export const SAMPLE_RATE = 16000;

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

export type ToWorker = { type: "check"; id: number; wave: Float32Array };
export type Scored = { start: number; seconds: number; score: number };

export type ToPage =
  | { type: "download"; loaded: number; total: number }
  | { type: "starting" }
  | { type: "progress"; id: number; done: number; total: number }
  | { type: "error"; id: number; reason: "download" | "run" }
  | {
      type: "result";
      id: number;
      info: ModelInfo;
      backend: "webgpu" | "wasm";
      ms: number;
      windows: Scored[];
    }
  /** Extra, overlapping windows for the timeline. They come after the result. */
  | { type: "detail"; id: number; windows: Scored[]; finished: boolean };

export type Part = Judged & { start: number; seconds: number };
export type Prediction = Judged & {
  id: number;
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
export class FriendlyError extends Error {
  constructor(
    message: string,
    /** Trying the same thing again may help. */
    readonly canRetry = false,
  ) {
    super(message);
  }
}

let worker: Worker | null = null;
let nextId = 1;
const listeners = new Set<(message: ToPage) => void>();
/** Everything so far for the newest clip: it can arrive before the timeline is on the page. */
let detail = { id: 0, windows: [] as Scored[], finished: false };

function send(message: ToWorker) {
  if (!worker) {
    worker = new Worker(new URL("./detector.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = ({ data }: MessageEvent<ToPage>) => {
      if (data.type === "detail") {
        const before = detail.id === data.id ? detail.windows : [];
        detail = { id: data.id, windows: [...before, ...data.windows], finished: data.finished };
      }
      listeners.forEach((hear) => hear(data));
    };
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
    if (message.type === "detail") return;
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

/** All extra windows so far for the timeline of the clip with this id, now and whenever more come. */
export function onDetail(id: number, update: (windows: Scored[], finished: boolean) => void) {
  const hear = (message: ToPage) => {
    if (message.type === "detail" && message.id === id) update(detail.windows, detail.finished);
  };
  listeners.add(hear);
  if (detail.id === id) update(detail.windows, detail.finished);
  return () => void listeners.delete(hear);
}

/**
 * One result per second of the clip: the average of every window that covers that second. The
 * model listens to 4 seconds at a time, so neighbouring seconds always share some evidence.
 */
export function perSecond(windows: Scored[], covered: number, calibration: Calibration): Part[] {
  return Array.from({ length: Math.ceil(covered) }, (_, start) => {
    const seconds = Math.min(1, covered - start);
    const middle = start + seconds / 2;
    const over = windows.filter((w) => w.start <= middle && middle < w.start + w.seconds);
    return { start, seconds, ...judge(mean(over.map((w) => w.score)), calibration) };
  });
}

/** Scores a mono clip at SAMPLE_RATE. It stays on this device. */
export function check(wave: Float32Array): Promise<Prediction> {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    const hear = (message: ToPage) => {
      if (!("id" in message) || (message.id !== id && message.id !== -1)) return;
      if (message.type === "progress" || message.type === "detail") return;
      listeners.delete(hear);
      if (message.type === "error") {
        reject(
          new FriendlyError(
            message.reason === "download"
              ? "The detector didn't finish downloading. Check your connection and try again. Your clip is still here."
              : "The detector couldn't run in this browser. Try a newer browser, or a computer instead of a phone.",
            message.reason === "download",
          ),
        );
        return;
      }
      const { info, windows, backend, ms } = message;
      const overall = judge(mean(windows.map((w) => w.score)), info.calibration);
      resolve({
        id,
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
    send({ type: "check", id, wave });
  });
}
