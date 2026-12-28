/** Vertical bars, one per peak. Bars up to `progress` (0-1) are drawn in full ink. */
export function Waveform({ peaks, progress }: { peaks: number[]; progress: number }) {
  return (
    <svg
      viewBox={`0 0 ${peaks.length * 4} 64`}
      preserveAspectRatio="none"
      className="h-16 w-full"
      role="img"
      aria-label="Waveform of your clip"
    >
      {peaks.map((peak, i) => {
        const height = Math.max(2, peak * 60);
        return (
          <rect
            key={i}
            x={i * 4 + 0.75}
            y={32 - height / 2}
            width={2.5}
            height={height}
            className={i / peaks.length < progress ? "fill-ink" : "fill-muted/45"}
          />
        );
      })}
    </svg>
  );
}
