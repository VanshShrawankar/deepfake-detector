"use client";

import { m } from "framer-motion";
import type { Prediction } from "@/lib/detector";
import { confidenceLabel, explain, warning } from "@/lib/explain";
import type { Sample } from "@/lib/samples";
import { Gauge } from "./gauge";
import { Strictness } from "./strictness";
import { Timeline } from "./timeline";

const LOOKS = {
  REAL: { color: "text-real", icon: "m4 13 5 5L20 6" },
  FAKE: { color: "text-fake", icon: "M12 4 22 20H2zM12 10.5v3.5M12 17v.01" },
  UNSURE: { color: "text-unsure", icon: "M8.5 9a3.5 3.5 0 1 1 5 3.2c-1 .5-1.5 1-1.5 2.3M12 19v.01" },
};

export function summary(result: Prediction): string {
  const careful = warning(result);
  const verdict = result.verdict === "UNSURE"
    ? `Unsure, leaning ${result.leaning.toLowerCase()}`
    : `${result.verdict}, ${confidenceLabel(result.confidence)} confidence`;
  return careful ? `${verdict}. ${careful}` : verdict;
}

export function ResultCard({ result, sample }: { result: Prediction; sample: Sample | null }) {
  const { color, icon } = LOOKS[result.verdict];
  const unsure = result.verdict === "UNSURE";
  const careful = warning(result);
  return (
    <div className="space-y-8">
      {result.testOnly && (
        <p className="rounded-lg border border-line bg-page px-4 py-3 text-sm">
          <strong>Test model:</strong> it is not the finished detector, so don&apos;t rely on this verdict.
        </p>
      )}
      <div className="grid items-center gap-6 rounded-card border border-line bg-page/60 p-5 sm:grid-cols-2 sm:p-8">
        <m.div initial={{ opacity: 0, scale: 0.92 }} animate={{ opacity: 1, scale: 1 }}>
          <p className="text-muted">{unsure ? "The detector is" : "This voice sounds"}</p>
          <p className={`mt-1 flex items-center gap-3 font-display text-5xl font-bold tracking-tight sm:text-6xl ${color}`}>
            <svg viewBox="0 0 24 24" className="size-11 shrink-0" fill="none" stroke="currentColor"
              strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <m.path
                d={icon}
                initial={{ pathLength: 0 }}
                animate={{ pathLength: 1 }}
                transition={{ duration: 0.6, delay: 0.2 }}
              />
            </svg>
            {result.verdict}
          </p>
          <p className="mt-3 text-lg">
            {unsure ? (
              <>
                leaning <strong>{result.leaning.toLowerCase()}</strong>
              </>
            ) : (
              <>
                <strong className="font-mono">{confidenceLabel(result.confidence)}</strong>{" "}
                <span className="text-muted">confidence</span>
              </>
            )}
          </p>
        </m.div>
        <Gauge result={result} label={summary(result)} />
      </div>

      {careful && (
        <p className="rounded-lg border border-unsure px-5 py-4 font-medium">{careful}</p>
      )}

      {sample && <Truth sample={sample} result={result} />}

      <Timeline key={result.id} result={result} />

      <details open className="group rounded-card border border-line">
        <summary className="flex list-none items-center justify-between gap-4 px-5 py-4 font-display text-lg font-semibold [&::-webkit-details-marker]:hidden">
          Explain this result
          <svg viewBox="0 0 20 20" className="size-5 transition-transform group-open:rotate-180" fill="none"
            stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="m5 7.5 5 5 5-5" />
          </svg>
        </summary>
        <div className="space-y-7 border-t border-line px-5 py-6">
          <div className="max-w-prose space-y-3">
            {explain(result).map((line) => (
              <p key={line}>{line}</p>
            ))}
          </div>
          <Strictness key={result.id} result={result} />
          <div>
            <h3 className="font-semibold">Why this can be wrong</h3>
            <p className="mt-1 max-w-prose text-muted">
              The model only knows the kinds of fakes it has trained on, and it hasn&apos;t trained on every
              voice-cloning tool. Noise, compression and phone lines confuse it too. Confidence is a rescaled
              score, not the chance that it is right.
            </p>
          </div>
        </div>
      </details>

      <p className="font-mono text-xs leading-relaxed text-muted">
        {result.seconds.toFixed(1)} s checked in {(result.ms / 1000).toFixed(1)} s on your{" "}
        {result.backend === "webgpu" ? "graphics chip" : "processor"} · score {result.score.toFixed(2)} ·
        cutoff {result.calibration.threshold.toFixed(2)} (lower means fake) · {result.model}
      </p>
    </div>
  );
}

function Truth({ sample, result }: { sample: Sample; result: Prediction }) {
  const outcome =
    result.verdict === "UNSURE"
      ? "The detector couldn't decide."
      : result.verdict === sample.truth
        ? "The detector got it right."
        : "The detector got it wrong.";
  return (
    <m.p
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 0.7 }}
      className="rounded-lg border border-line px-5 py-4"
    >
      <strong>The truth: {sample.truth === "REAL" ? "a real person" : `a clone made with ${sample.maker}`}.</strong>{" "}
      {outcome}
    </m.p>
  );
}
