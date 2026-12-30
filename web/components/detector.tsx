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
  MODEL_URL,
  onStatus,
  prepare,
  type Prediction,
  type Status,
} from "@/lib/detector";
import { ClipPlayer } from "./clip-player";
import { Progress } from "./progress";
import { Recorder } from "./recorder";
import { ResultCard } from "./result-card";

export function Detector() {
  const [clip, setClip] = useState<Clip | null>(null);
  const [recording, setRecording] = useState<Recording | null>(null);
  const [starting, setStarting] = useState(false);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<Status>({ step: "idle" });
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState<string | null>(null);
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
    if (result) resultBox.current?.focus();
  }, [result]);

  function showError(problem: unknown) {
    setError(
      problem instanceof FriendlyError ? problem.message : "Something went wrong. Please try again.",
    );
  }

  function reset() {
    latest.current += 1;
    setClip(null);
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
      prepare();
    } catch (problem) {
      if (id === latest.current) showError(problem);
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
      if (id === latest.current) showError(problem);
    } finally {
      if (id === latest.current) setBusy(false);
    }
  }

  return (
    <div className="rounded-2xl border border-line bg-surface p-5 sm:p-8">
      {!MODEL_URL && (
        <p className="mb-5 rounded-lg border border-line bg-page px-4 py-3 text-sm">
          The detector isn&apos;t connected yet, so clips can&apos;t be checked. Please come back soon.
        </p>
      )}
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
          <ClipPlayer key={clip.url} clip={clip} />
          <div className="flex flex-wrap gap-3">
            <button
              type="button"
              onClick={analyse}
              disabled={busy}
              className="rounded-full border border-ink bg-ink px-6 py-3 font-medium text-page disabled:opacity-60"
            >
              {busy ? "Checking…" : result ? "Check again" : "Check this voice"}
            </button>
            <button
              type="button"
              onClick={reset}
              className="rounded-full border border-line px-6 py-3 font-medium hover:bg-page"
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
          className={`flex flex-col items-center gap-5 rounded-xl border-2 border-dashed px-4 py-12 text-center ${dragging ? "border-real bg-page" : "border-line"}`}
        >
          <p className="font-display text-2xl font-semibold">Drop a voice clip here</p>
          <div className="flex flex-wrap justify-center gap-3">
            <button
              type="button"
              onClick={() => input.current?.click()}
              className="rounded-full border border-ink bg-ink px-6 py-3 font-medium text-page"
            >
              Choose a file
            </button>
            <button
              type="button"
              onClick={record}
              disabled={starting}
              className="rounded-full border border-line px-6 py-3 font-medium hover:bg-page disabled:opacity-60"
            >
              {starting ? "Waiting for microphone…" : "Record my voice"}
            </button>
          </div>
          <p className="text-sm text-muted">
            WAV, MP3, M4A or WebM, up to {MAX_SECONDS} seconds. Your audio never leaves this device.
          </p>
        </div>
      )}

      {(busy || status.step === "download") && (
        <div className="mt-5">
          <Progress status={status} />
        </div>
      )}
      <p className="sr-only" aria-live="polite">
        {busy && "Checking your clip"}
      </p>
      {error && (
        <p role="alert" className="mt-5 rounded-lg border border-fake px-4 py-3">
          {error}
        </p>
      )}
      {result && (
        <div
          ref={resultBox}
          tabIndex={-1}
          role="region"
          aria-label="Your result"
          className="mt-8 scroll-mt-20 border-t border-line pt-8 outline-none"
        >
          <ResultCard result={result} />
        </div>
      )}
    </div>
  );
}
