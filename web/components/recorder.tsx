"use client";

import { useEffect, useRef, useState } from "react";
import { MAX_SECONDS, type Recording } from "@/lib/audio";

const BARS = 40;

/** Live level meter and timer, shown while the microphone is on. */
export function Recorder({ recording }: { recording: Recording }) {
  const [levels, setLevels] = useState<number[]>(() => Array(BARS).fill(0));
  const [seconds, setSeconds] = useState(0);
  const stopButton = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    stopButton.current?.focus();
    const started = performance.now();
    const timer = setInterval(() => {
      setLevels((previous) => [...previous.slice(1), recording.level()]);
      setSeconds(Math.min(MAX_SECONDS, (performance.now() - started) / 1000));
    }, 80);
    return () => clearInterval(timer);
  }, [recording]);

  return (
    <div className="flex flex-col items-center gap-5 py-6">
      <div className="flex h-16 w-full max-w-md items-center justify-between" aria-hidden="true">
        {levels.map((level, i) => (
          <span
            key={i}
            className="w-1 rounded-full bg-accent"
            style={{ height: `${Math.max(4, level * 64)}px` }}
          />
        ))}
      </div>
      <p className="flex items-center gap-2 font-mono">
        <span className="size-2.5 animate-pulse rounded-full bg-fake" aria-hidden="true" />
        Recording: {Math.floor(seconds)} of {MAX_SECONDS} s
      </p>
      <button
        ref={stopButton}
        type="button"
        onClick={recording.stop}
        className="btn btn-main"
      >
        Stop recording
      </button>
    </div>
  );
}
