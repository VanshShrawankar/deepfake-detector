/** Vertical bars, one per peak. Bars up to `progress` (0-1) are highlighted. */
export function Waveform({
  peaks,
  progress,
  scanning,
}: {
  peaks: number[];
  progress: number;
  scanning: boolean;
}) {
  return (
    <div className="relative overflow-x-clip">
    <svg
      viewBox={`0 0 ${peaks.length * 4} 64`}
      preserveAspectRatio="none"
      className={`h-20 w-full ${scanning ? "wave-live" : ""}`}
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
            className={i / peaks.length < progress ? "fill-accent" : scanning ? "fill-accent/50" : "fill-muted/60"}
          />
        );
      })}
    </svg>
      {scanning && (
        <div className="scan-sweep absolute inset-0" aria-hidden="true">
          <span className="absolute inset-y-0 left-0 w-0.5 bg-accent" />
        </div>
      )}
    </div>
  );
}
