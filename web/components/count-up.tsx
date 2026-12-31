"use client";

import { animate, useInView, useReducedMotion } from "framer-motion";
import { useEffect, useRef } from "react";

/** Counts up to `value` the first time it is seen. The page itself always contains the final number. */
export function CountUp({ value, digits = 0, suffix = "" }: { value: number; digits?: number; suffix?: string }) {
  const box = useRef<HTMLSpanElement>(null);
  const seen = useInView(box, { once: true, amount: 0.8 });
  const still = useReducedMotion();
  const final = value.toFixed(digits) + suffix;

  useEffect(() => {
    const element = box.current;
    if (!seen || still || !element) return;
    const counting = animate(0, value, {
      duration: 1.1,
      ease: [0.16, 1, 0.3, 1],
      onUpdate: (now) => (element.textContent = now.toFixed(digits) + suffix),
    });
    return () => {
      counting.stop();
      element.textContent = final;
    };
  }, [seen, still, value, digits, suffix, final]);

  return (
    <>
      <span ref={box} aria-hidden="true">{final}</span>
      <span className="sr-only">{final}</span>
    </>
  );
}
