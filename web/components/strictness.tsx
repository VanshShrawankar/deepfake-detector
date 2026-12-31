"use client";

import { useEffect, useState } from "react";
import type { Prediction } from "@/lib/detector";
import { LIVE, outOf100, type Scores } from "@/lib/results";
import { HIGH, loadScores, LOW, mistakes } from "@/lib/scores";

const clamp = (value: number) => Math.min(HIGH, Math.max(LOW, value));

/** "What if the detector were stricter?", for the visitor's own clip. */
export function Strictness({ result }: { result: Prediction }) {
  const usual = result.calibration.threshold;
  const [cutoff, setCutoff] = useState(usual);
  const [scores, setScores] = useState<Scores | null>(null);
  useEffect(() => {
    let here = true;
    loadScores().then((found) => here && setScores(found), () => {}); // the slider also works without them
    return () => void (here = false);
  }, []);

  const clips = scores?.in_the_wild?.[LIVE];
  const cost = clips && mistakes(clips, cutoff);
  const says = result.score > cutoff ? "real" : "fake";
  const at = (score: number) => `${((HIGH - clamp(score)) / (HIGH - LOW)) * 100}%`;

  return (
    <div>
      <h3 className="font-semibold">What if it were stricter?</h3>
      <p className="mt-1 max-w-prose text-muted">
        The verdict depends on where the line between real and fake is drawn. Move it and see when your clip changes sides.
      </p>
      {/* The thumb is 1.75rem wide, so its middle travels between two half-thumb margins. */}
      <div className="relative mx-3.5 mt-6 h-5 text-xs" aria-hidden="true">
        <span className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: `clamp(1.75rem, ${at(result.score)}, calc(100% - 1.75rem))` }}>
          your clip
        </span>
      </div>
      <div className="relative mx-3.5 h-2" aria-hidden="true">
        <span className="absolute h-2 w-0.5 -translate-x-1/2 bg-ink" style={{ left: at(result.score) }} />
      </div>
      <input
        type="range"
        className="slider"
        aria-label="How strict the detector is, for your clip"
        aria-valuetext={`Cutoff ${cutoff.toFixed(1)}: your clip would be called ${says}`}
        min={-HIGH}
        max={-LOW}
        step={0.1}
        value={-cutoff}
        onChange={(e) => setCutoff(-Number(e.target.value))}
      />
      <div className="flex justify-between gap-4 text-sm text-muted" aria-hidden="true">
        <span>Stricter</span>
        <span>More trusting</span>
      </div>
      <p className="mt-4" data-testid="strictness">
        With this line, your clip counts as <strong className={says === "real" ? "text-real" : "text-fake"}>{says}</strong>.
        {cost && (
          <span className="text-muted">
            {" "}On internet clips it would miss {outOf100(cost.missed)} of 100 fakes and call {outOf100(cost.alarms)} of 100
            real voices fake.
          </span>
        )}
      </p>
      {cutoff !== usual && (
        <button type="button" className="link mt-2 py-2 text-sm" onClick={() => setCutoff(usual)}>
          Back to the detector&apos;s own line
        </button>
      )}
    </div>
  );
}
