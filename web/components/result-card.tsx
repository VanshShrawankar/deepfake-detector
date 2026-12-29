import Image from "next/image";
import type { Prediction } from "@/lib/api";
import { confidenceLabel, explain } from "@/lib/explain";

const LOOKS = {
  REAL: { color: "text-real", icon: "m4 13 5 5L20 6" },
  FAKE: { color: "text-fake-text", icon: "M12 4 22 20H2zM12 10.5v3.5M12 17v.01" },
  UNSURE: { color: "text-ink", icon: "M8.5 9a3.5 3.5 0 1 1 5 3.2c-1 .5-1.5 1-1.5 2.3M12 19v.01" },
};

export function ResultCard({ result }: { result: Prediction }) {
  const { color, icon } = LOOKS[result.verdict];
  const unsure = result.verdict === "UNSURE";
  const summary = unsure
    ? `Unsure, leaning ${result.leaning.toLowerCase()}`
    : `${result.verdict}, ${confidenceLabel(result.confidence)} confidence`;
  return (
    <div className="space-y-6">
      {result.mock && (
        <p className="rounded-lg border border-line bg-page px-4 py-3 text-sm">
          <strong>Demo mode:</strong> this result is made up. No trained model is connected yet.
        </p>
      )}
      {result.is_dummy && (
        <p className="rounded-lg border border-line bg-page px-4 py-3 text-sm">
          <strong>Test model:</strong> it was trained on noise, so this verdict means nothing.
        </p>
      )}
      <div className="flex flex-wrap items-end justify-between gap-x-8 gap-y-2">
        <div>
          <p className="text-sm text-muted">{unsure ? "The detector is" : "This voice sounds"}</p>
          <p
            className={`flex items-center gap-3 font-display text-6xl font-bold ${color}`}
          >
            <svg viewBox="0 0 24 24" className="size-10" fill="none" stroke="currentColor"
              strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d={icon} />
            </svg>
            {result.verdict}
          </p>
        </div>
        <p className="text-lg">
          {unsure ? (
            <>
              <span className="text-muted">leaning</span>{" "}
              <strong>{result.leaning.toLowerCase()}</strong>
            </>
          ) : (
            <>
              <strong>{confidenceLabel(result.confidence)}</strong>{" "}
              <span className="text-muted">confidence</span>
            </>
          )}
        </p>
      </div>

      <Meter fakeScore={result.fake_score} label={summary} />

      <div className="max-w-prose space-y-3">
        {explain(result).map((line) => (
          <p key={line}>{line}</p>
        ))}
      </div>

      <figure>
        <Image
          unoptimized
          src={`data:image/png;base64,${result.spectrogram_png}`}
          width={1170}
          height={780}
          alt="Two spectrograms of the clip. The lower one highlights in orange the areas that pushed the model towards fake."
          className="h-auto w-full rounded-lg border border-line bg-white"
        />
        <figcaption className="mt-2 text-sm text-muted">
          A spectrogram is a picture of sound: time runs left to right, and pitch goes from low to
          high. Orange marks what looked fake.
        </figcaption>
      </figure>

      <p className="text-sm text-muted">
        Checked {result.duration_seconds.toFixed(1)} s of audio in{" "}
        {(result.processing_ms / 1000).toFixed(1)} s. Raw score {result.score.toFixed(2)}; the
        cutoff is {result.threshold.toFixed(2)}, and lower means more likely fake. Confidence is a
        rescaled score, not a true probability.
      </p>
    </div>
  );
}

/** Real on the left, fake on the right, and the cutoff in the middle. */
function Meter({ fakeScore, label }: { fakeScore: number; label: string }) {
  const position = Math.min(98.5, Math.max(1.5, fakeScore * 100));
  return (
    <div
      role="meter"
      aria-label="Real to fake"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(fakeScore * 100)}
      aria-valuetext={label}
    >
      <div className="relative py-2">
        <div className="flex gap-0.5">
          <div className="h-2.5 flex-1 rounded-l-full bg-real" />
          <div className="h-2.5 flex-1 rounded-r-full bg-fake" />
        </div>
        <span
          className="absolute top-1/2 size-6 -translate-x-1/2 -translate-y-1/2 rounded-full border-4 border-surface bg-ink"
          style={{ left: `${position}%` }}
        />
      </div>
      <div className="flex justify-between text-sm text-muted" aria-hidden="true">
        <span>Real</span>
        <span>Not sure</span>
        <span>Fake</span>
      </div>
    </div>
  );
}
