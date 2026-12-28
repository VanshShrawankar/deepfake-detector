/** Decorative: one voice whose second half has been cloned. */
export function HeroGraphic() {
  const bars = Array.from({ length: 44 }, (_, i) => {
    const phrase = Math.abs(Math.sin(i * 0.29)) * (0.55 + 0.45 * Math.abs(Math.sin(i * 1.7)));
    return { height: Math.round(12 + phrase * 210), fake: i >= 24 };
  });
  return (
    <div aria-hidden="true">
      <svg viewBox="0 0 440 240" className="w-full">
        {bars.map(({ height, fake }, i) => (
          <rect
            key={i}
            x={i * 10 + 2}
            y={120 - height / 2}
            width="6"
            height={height}
            rx="3"
            className={fake ? "fill-fake" : "fill-ink"}
          />
        ))}
      </svg>
      <div className="mt-3 flex text-sm text-muted">
        <span className="w-[54.5%]">A person speaking</span>
        <span>Their cloned voice</span>
      </div>
    </div>
  );
}
