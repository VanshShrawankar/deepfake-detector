export type Prediction = {
  verdict: "REAL" | "FAKE" | "UNSURE";
  /** The better guess, also when unsure. */
  leaning: "REAL" | "FAKE";
  score: number;
  threshold: number;
  unsure_low: number;
  unsure_high: number;
  fake_score: number;
  confidence: number;
  spectrogram_png: string;
  processing_ms: number;
  duration_seconds: number;
  windows: number;
  model: string;
  mock: boolean;
  is_dummy: boolean;
};

const TIMEOUT_MS = 180_000; // a sleeping server can take a while to start

/** An error whose message is written for the person using the site. */
export class FriendlyError extends Error {}

export async function predict(file: File, signal: AbortSignal): Promise<Prediction> {
  const body = new FormData();
  body.append("file", file);

  let response: Response;
  try {
    response = await fetch("/api/predict", {
      method: "POST",
      body,
      signal: AbortSignal.any([signal, AbortSignal.timeout(TIMEOUT_MS)]),
    });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new FriendlyError(
      "Couldn't reach the detector. Check your connection and try again in a minute.",
    );
  }
  if (response.ok) return response.json();

  const detail = await response.json().then(
    (json) => (typeof json?.detail === "string" ? json.detail : null),
    () => null,
  );
  if (response.status === 413) throw new FriendlyError(detail ?? "That file is too big.");
  throw new FriendlyError(detail ?? "Something went wrong on the server. Please try again.");
}

/** Wakes a sleeping server early. Resolves to null when it can't be reached. */
export async function health(signal: AbortSignal): Promise<{ connected: boolean; mock: boolean } | null> {
  try {
    const response = await fetch("/api/health", { signal });
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}
