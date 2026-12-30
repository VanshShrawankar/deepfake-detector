"use client";

import { m } from "framer-motion";
import type { Prediction } from "@/lib/detector";
import { judge } from "@/lib/verdict";

const point = (share: number, radius: number) => {
  const angle = Math.PI * (1 - share);
  return `${(100 + radius * Math.cos(angle)).toFixed(2)} ${(100 - radius * Math.sin(angle)).toFixed(2)}`;
};
const arc = (from: number, to: number) => `M${point(from, 82)}A82 82 0 0 1 ${point(to, 82)}`;

/** Real on the left, fake on the right, and the cutoff at the top. */
export function Gauge({ result, label }: { result: Prediction; label: string }) {
  const { fakeScore, calibration } = result;
  const low = judge(calibration.unsure_high, calibration).fakeScore;
  const high = judge(calibration.unsure_low, calibration).fakeScore;
  const band = high - low > 0.002;
  return (
    <div
      role="meter"
      aria-label="From real to fake"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(fakeScore * 100)}
      aria-valuetext={label}
      className="mx-auto w-full max-w-72"
    >
      <svg viewBox="0 0 200 116" aria-hidden="true" className="w-full">
        <g fill="none" strokeWidth="12">
          <path d={arc(0, (band ? low : 0.5) - 0.008)} className="stroke-real" />
          {band && <path d={arc(low, high)} className="stroke-unsure" />}
          <path d={arc((band ? high : 0.5) + 0.008, 1)} className="stroke-fake" />
        </g>
        <m.g
          initial={{ rotate: -90 }}
          animate={{ rotate: (fakeScore - 0.5) * 176 }}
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
