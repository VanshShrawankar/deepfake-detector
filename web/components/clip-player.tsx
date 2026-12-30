"use client";

import { useRef, useState } from "react";
import type { Clip } from "@/lib/audio";
import { Waveform } from "./waveform";

export function ClipPlayer({ clip, scanning }: { clip: Clip; scanning: boolean }) {
  const audio = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const [progress, setProgress] = useState(0);
  const [playable, setPlayable] = useState(true);

  function toggle() {
    const element = audio.current;
    if (!element) return;
    if (element.paused) element.play().catch(() => setPlayable(false));
    else element.pause();
  }

  return (
    <div className="flex items-center gap-4">
      <audio
        ref={audio}
        src={clip.url}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => setProgress(0)}
        onTimeUpdate={(e) =>
          // Recorded WebM files have no length of their own, so use the decoded one.
          setProgress(e.currentTarget.currentTime / clip.seconds)
        }
      />
      <button
        type="button"
        onClick={toggle}
        disabled={!playable}
        aria-label={playing ? "Pause" : "Play"}
        className="grid size-12 shrink-0 place-items-center rounded-full border border-line bg-raised transition-colors hover:border-accent disabled:opacity-40"
      >
        <svg viewBox="0 0 20 20" className="size-5" fill="currentColor" aria-hidden="true">
          <path d={playing ? "M5 4h3.5v12H5zM11.5 4H15v12h-3.5z" : "M6 3.5v13l10.5-6.5z"} />
        </svg>
      </button>
      <div className="min-w-0 flex-1">
        <Waveform peaks={clip.peaks} progress={progress} scanning={scanning} />
        <p className="mt-1 flex justify-between gap-4 text-sm text-muted">
          <span className="truncate">{clip.file.name}</span>
          <span className="shrink-0 font-mono">{clip.seconds.toFixed(1)} s</span>
        </p>
      </div>
    </div>
  );
}
