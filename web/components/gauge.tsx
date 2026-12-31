"use client";

import { m } from "framer-motion";
import type { Prediction } from "@/lib/detector";
import type { Calibration } from "@/lib/verdict";

const point = (share: number, radius: number) => {
  const angle = Math.PI * (1 - share);
  return `${(100 + radius * Math.cos(angle)).toFixed(2)} ${(100 - radius * Math.sin(angle)).toFixed(2)}`;
};
const arc = (from: number, to: number) => `M${point(from, 82)}A82 82 0 0 1 ${point(to, 82)}`;

/**
 * Where a score sits on the dial, from 0 (real) to 1 (fake). Real, unsure and fake each get a third,
 * because on the score's own scale "unsure" would fill nearly all of it. The cutoff is always at 0.5.
 */
export function dial(score: number, { threshold, unsure_low, unsure_high }: Calibration): number {
  const edge = unsure_high - unsure_low > 0.01 ? 1 / 6 : 0; // half the width of the unsure part
  const far = (distance: number) => (0.5 - edge) * (1 - Math.exp(-distance / 6));
  if (score > unsure_high) return 0.5 - edge - far(score - unsure_high);
  if (score <= unsure_low) return 0.5 + edge + far(unsure_low - score);
  return score > threshold
    ? 0.5 - (edge * (score - threshold)) / (unsure_high - threshold)
    : 0.5 + (edge * (threshold - score)) / (threshold - unsure_low);
}

/** Real on the left, fake on the right, and the cutoff at the top. */
export function Gauge({ result, label }: { result: Prediction; label: string }) {
  const { score, calibration } = result;
  const at = dial(score, calibration);
  const band = calibration.unsure_high - calibration.unsure_low > 0.01;
  return (
    <div
      role="meter"
      aria-label="From real to fake"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(at * 100)}
      aria-valuetext={label}
      className="mx-auto w-full max-w-72"
    >
      <svg viewBox="0 0 200 116" aria-hidden="true" className="w-full">
        <g fill="none" strokeWidth="12">
          <path d={arc(0, (band ? 1 / 3 : 0.5) - 0.008)} className="stroke-real" />
          {band && <path d={arc(1 / 3, 2 / 3)} className="stroke-unsure" />}
          <path d={arc((band ? 2 / 3 : 0.5) + 0.008, 1)} className="stroke-fake" />
        </g>
        <m.g
          initial={{ rotate: -90 }}
          animate={{ rotate: (at - 0.5) * 176 }}
          transition={{ type: "spring", stiffness: 60, damping: 11, delay: 0.15 }}
          style={{ originX: "100px", originY: "100px", transformBox: "view-box" }}
        >
          <path d="M97 100 100 32l3 68z" className="fill-ink" />
        </m.g>
        <circle cx="100" cy="100" r="7" className="fill-ink" />
      </svg>
      <div className="-mt-1 flex justify-between text-sm text-muted" aria-hidden="true">
        <span>Real</span>
        <span>Fake</span>
      </div>
    </div>
  );
}
