"use client";

import { useEffect, useRef, useState } from "react";
import {
  ACCEPT,
  loadClip,
  MAX_SECONDS,
  startRecording,
  type Clip,
  type Recording,
} from "@/lib/audio";
import {
  check,
  FriendlyError,
  onStatus,
  type Prediction,
  type Status,
} from "@/lib/detector";
import { ClipPlayer } from "./clip-player";
import { Progress } from "./progress";
import { Recorder } from "./recorder";
import { sampleFile, samples, type Sample } from "@/lib/samples";
import { useCanRecord, useSupported } from "@/lib/support";
import { ErrorBox, type Problem } from "./error-box";
import { HeroWave } from "./hero-wave";
import { ResultCard, summary } from "./result-card";

export function Detector() {
  const [clip, setClip] = useState<Clip | null>(null);
  const [recording, setRecording] = useState<Recording | null>(null);
  const [starting, setStarting] = useState(false);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<Status>({ step: "idle" });
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState<Problem | null>(null);
  const supported = useSupported();
  const canRecord = useCanRecord();
  const [sample, setSample] = useState<Sample | null>(null);
  const [dragging, setDragging] = useState(false);

  const input = useRef<HTMLInputElement>(null);
  const resultBox = useRef<HTMLDivElement>(null);
  const live = useRef<Recording | null>(null);
  const latest = useRef(0); // number of the newest clip, so a slower older one can't replace it

  useEffect(() => onStatus(setStatus), []);

  useEffect(() => () => live.current?.stop(), []); // turns the microphone off

  useEffect(() => {
    if (clip) return () => URL.revokeObjectURL(clip.url);
  }, [clip]);

  useEffect(() => {
    if (result) resultBox.current?.scrollIntoView({ block: "start" });
  }, [result]);

  function showError(problem: unknown, retry?: () => void) {
    setError(
      problem instanceof FriendlyError
        ? { message: problem.message, retry: problem.canRetry ? retry : undefined }
        : { message: "Something went wrong. Please try again.", retry },
    );
  }

  function reset() {
    latest.current += 1;
    setClip(null);
    setSample(null);
    setResult(null);
    setError(null);
    setBusy(false);
  }

  async function choose(file: File | undefined) {
    if (!file) return;
    reset();
    const id = latest.current;
    try {
      const loaded = await loadClip(file);
      if (id !== latest.current) return URL.revokeObjectURL(loaded.url);
      setClip(loaded);
    } catch (problem) {
      if (id === latest.current) showError(problem);
    }
  }

  async function trySample(chosen: Sample) {
    reset();
    const id = latest.current;
    try {
      const file = await sampleFile(chosen);
      if (id !== latest.current) return;
      await choose(file);
      if (latest.current === id + 1) setSample(chosen); // nothing else was chosen meanwhile
    } catch {
      if (id === latest.current) {
        setError({
          message: "Couldn't load that sample. Check your connection and try again.",
          retry: () => void trySample(chosen),
        });
      }
    }
  }

  async function record() {
    reset();
    setStarting(true);
    try {
      const started = await startRecording();
      live.current = started;
      setRecording(started);
      const file = await started.done;
      live.current = null;
      setRecording(null);
      await choose(file);
    } catch (problem) {
      showError(problem);
    } finally {
      setStarting(false);
    }
  }

  async function analyse() {
    if (!clip) return;
    const id = latest.current;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const prediction = await check(clip.wave);
      if (id === latest.current) setResult(prediction);
    } catch (problem) {
      if (id === latest.current) showError(problem, () => void analyse());
    } finally {
      if (id === latest.current) setBusy(false);
    }
  }

  if (!supported) {
    return (
      <div className="card stage p-6 sm:p-10">
        <h2 className="text-heading font-semibold">This browser is too old for the detector</h2>
        <p className="mt-3 max-w-prose text-muted">
          The detector runs on your own device, and this browser is missing a part it needs. Please open this page in a
          current version of Chrome, Edge, Safari or Firefox. The results further down work here too.
        </p>
      </div>
    );
  }

  return (
    <div className="card stage p-4 sm:p-8">
      {/* Outside the drop area, so choosing another clip works from every state. */}
      <input
        ref={input}
        type="file"
        accept={ACCEPT}
        className="hidden"
        aria-label="Audio file"
        onChange={(e) => {
          void choose(e.target.files?.[0]);
          e.target.value = ""; // so the same file can be picked twice
        }}
      />

      {recording ? (
        <Recorder recording={recording} />
      ) : clip ? (
        <div className="space-y-5">
          <ClipPlayer key={clip.url} clip={clip} scanning={busy} />
          <div className="flex flex-wrap gap-3">
            <button
              type="button"
              onClick={analyse}
              disabled={busy}
              className="btn btn-main"
            >
              {busy ? "Checking…" : result ? "Check again" : "Check this voice"}
            </button>
            <button
              type="button"
              onClick={reset}
              className="btn"
            >
              Use another clip
            </button>
          </div>
        </div>
      ) : (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            void choose(e.dataTransfer.files[0]);
          }}
          className={`flex flex-col items-center gap-5 rounded-card border border-dashed px-4 pt-6 pb-8 text-center transition-colors ${dragging ? "border-accent bg-accent/5" : "border-edge bg-page/60"}`}
        >
          <HeroWave />
          <p className="font-display text-heading font-semibold">{dragging ? "Let go to load it" : "Drop a voice clip here"}</p>
          <div className="flex flex-wrap justify-center gap-3">
            <button
              type="button"
              onClick={() => input.current?.click()}
              className="btn btn-main"
            >
              Choose a file
            </button>
            <button
              type="button"
              onClick={record}
              disabled={starting || !canRecord}
              className="btn"
            >
              {starting ? "Waiting for microphone…" : "Record my voice"}
            </button>
          </div>
          <p className="max-w-md text-sm text-balance text-muted">
            WAV, MP3, M4A or WebM, up to {MAX_SECONDS} seconds. The first check downloads the detector (135 MB, once).
            {!canRecord && " This browser can't record here, so please upload a file."}
          </p>
        </div>
      )}

      {(busy || status.step === "download") && (
        <div className="mt-5">
          <Progress status={status} />
        </div>
      )}
      <p className="sr-only" aria-live="polite">
        {busy ? "Checking your clip" : result ? `Verdict: ${summary(result)}` : ""}
      </p>
      {error && <ErrorBox problem={error} />}
      {result && (
        <div
          ref={resultBox}
          role="region"
          aria-label="Your result"
          className="mt-8 scroll-my-20 border-t border-line pt-8"
        >
          <ResultCard result={result} sample={sample} />
        </div>
      )}

      {!recording && (
        <div className="mt-8 border-t border-line pt-6">
          <h2 className="font-semibold">Or try a sample: person or clone?</h2>
          <div className="mt-3 grid grid-cols-3 gap-2 sm:grid-cols-6">
            {samples.map((s) => (
              <button
                key={s.id}
                type="button"
                aria-pressed={sample?.id === s.id}
                onClick={() => trySample(s)}
                className="btn flex-col gap-0 border-line bg-page/60 px-2 aria-pressed:border-accent aria-pressed:text-accent"
              >
                Voice {s.id.toUpperCase()}
                <span className="font-mono text-xs font-normal text-muted">{s.seconds.toFixed(1)} s</span>
              </button>
            ))}
          </div>
          <p className="mt-3 text-sm text-muted">
            Listen, guess, then check. Hand-picked to include some that fool the detector, so this isn&apos;t a
            score. Voices from{" "}
            <a className="link" href="https://www.openslr.org/12/">LibriSpeech</a> (CC BY 4.0); clones made
            with Chatterbox and Qwen3-TTS.
          </p>
        </div>
      )}
    </div>
  );
}
