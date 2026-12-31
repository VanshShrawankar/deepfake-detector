/** Decorative: a voice is scanned, and its second half turns out to be cloned. */
export function HeroWave() {
  const bars = Array.from({ length: 56 }, (_, i) => {
    const phrase = Math.abs(Math.sin(i * 0.23)) * (0.5 + 0.5 * Math.abs(Math.sin(i * 1.7)));
    return { x: i * 10 + 2, height: Math.round(10 + phrase * 112), delay: ((i * 7) % 16) / 10 };
  });
  const draw = (color: (i: number) => string) =>
    bars.map(({ x, height, delay }, i) => (
      <rect
        key={x}
        x={x}
        y={65 - height / 2}
        width="5"
        height={height}
        rx="2.5"
        className={`voice-bar ${color(i)}`}
        style={{ animationDelay: `-${delay}s` }}
      />
    ));
  return (
    <div aria-hidden="true" className="relative w-full max-w-md overflow-x-clip">
      <svg viewBox="0 0 560 130" className="w-full">
        {draw(() => "fill-line")}
      </svg>
      <svg viewBox="0 0 560 130" className="voice-found absolute inset-0 w-full">
        {draw((i) => (i < 31 ? "fill-real" : "fill-fake"))}
      </svg>
      <div className="voice-scan absolute inset-0">
        <span className="absolute inset-y-0 left-0 w-0.5 bg-accent" />
      </div>
      <div className="mt-2 flex text-left font-mono text-xs text-muted">
        <span className="w-[55%]">person</span>
        <span>clone</span>
      </div>
    </div>
  );
}
