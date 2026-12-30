"use client";

import { useEffect, useRef, useState } from "react";
import { FriendlyError, health, predict, type Prediction } from "@/lib/api";
import { ACCEPT, loadClip, startRecording, type Clip, type Recording } from "@/lib/audio";
import { MAX_SECONDS } from "@/lib/limits";
import { ClipPlayer } from "./clip-player";
import { Recorder } from "./recorder";
import { ResultCard } from "./result-card";

const SLOW_AFTER_MS = 6000;

export function Detector() {
  const [clip, setClip] = useState<Clip | null>(null);
  const [recording, setRecording] = useState<Recording | null>(null);
  const [starting, setStarting] = useState(false);
  const [busy, setBusy] = useState(false);
  const [slow, setSlow] = useState(false);
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [mock, setMock] = useState(false);
  const [connected, setConnected] = useState(true);

  const input = useRef<HTMLInputElement>(null);
  const resultBox = useRef<HTMLDivElement>(null);
  const request = useRef<AbortController | null>(null);
  const live = useRef<Recording | null>(null);
  const latest = useRef(0); // number of the newest clip, so a slower older one can't replace it

  useEffect(() => {
    const controller = new AbortController();
    void health(controller.signal).then((status) => {
      if (!status) return;
      setMock(status.mock);
      setConnected(status.connected);
    });
    return () => {
      controller.abort();
      request.current?.abort();
      live.current?.stop(); // turns the microphone off
    };
  }, []);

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
    request.current?.abort();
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
      if (id === latest.current) setClip(loaded);
      else URL.revokeObjectURL(loaded.url);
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
    const controller = new AbortController();
    request.current = controller;
    setBusy(true);
    setSlow(false);
    setError(null);
    setResult(null);
    const timer = setTimeout(() => setSlow(true), SLOW_AFTER_MS);
    try {
      const prediction = await predict(clip.upload, controller.signal);
      if (!controller.signal.aborted) setResult(prediction);
    } catch (problem) {
      if (!controller.signal.aborted) showError(problem);
    } finally {
      clearTimeout(timer);
      if (request.current === controller) setBusy(false);
    }
  }

  return (
    <div className="rounded-2xl border border-line bg-surface p-5 sm:p-8">
      {!connected && (
        <p className="mb-5 rounded-lg border border-line bg-page px-4 py-3 text-sm">
          The detector isn&apos;t connected yet, so clips can&apos;t be checked. Please come back soon.
        </p>
      )}
      {mock && !result && (
        <p className="mb-5 rounded-lg border border-line bg-page px-4 py-3 text-sm">
          <strong>Demo mode:</strong> results are made up until a trained model is connected.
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
            WAV, MP3, M4A or WebM, up to {MAX_SECONDS} seconds. Your audio isn&apos;t stored.
          </p>
        </div>
      )}

      <div aria-live="polite">
        {busy && (
          <p className="mt-5 text-muted">
            {slow
              ? "Still working. If nobody has used the detector for a while, it can take a minute or two to wake up."
              : "Listening to your clip…"}
          </p>
        )}
      </div>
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
