"use client";

import { m } from "framer-motion";
import { useEffect, useState } from "react";
import { onDetail, perSecond, type Part, type Prediction, type Scored } from "@/lib/detector";
import { confidenceLabel } from "@/lib/explain";

const FILL = { REAL: "bg-real", FAKE: "bg-fake", UNSURE: "bg-unsure" };
const WORD = { REAL: "real", FAKE: "fake", UNSURE: "unsure" };
const time = (seconds: number) => `${seconds.toFixed(1)} s`;

/** One bar per second: above the line leans fake, below it leans real. */
export function Timeline({ result }: { result: Prediction }) {
  const { id, parts, calibration } = result;
  const last = parts[parts.length - 1];
  const covered = last.start + last.seconds;
  const [extra, setExtra] = useState<Scored[]>([]);
  const [finished, setFinished] = useState(false);
  const [picked, setPicked] = useState<number | null>(null);

  useEffect(
    () =>
      onDetail(id, (windows, done) => {
        setExtra(windows);
        setFinished(done);
      }),
    [id],
  );

  const seconds = perSecond([...parts, ...extra], covered, calibration);
  const shown = picked === null ? null : seconds[picked];

  return (
    <figure>
      <figcaption>
        <h3 className="text-lg font-semibold">Second by second</h3>
        <p className="mt-1 text-sm text-muted">
          Up leans fake, down leans real.{" "}
          {parts.length === 1
            ? "The model needs about 4 seconds at a time, so a clip this short gets one score."
            : "The model listens to about 4 seconds at a time, so changes look gradual."}
        </p>
      </figcaption>
      <div
        className="mt-4 grid grid-cols-[auto_1fr] gap-x-3"
        onPointerLeave={() => setPicked(null)}
      >
        <div className="flex h-36 flex-col justify-between text-xs text-muted" aria-hidden="true">
          <span>Fake</span>
          <span>Cutoff</span>
          <span>Real</span>
        </div>
        <div className="relative flex h-36" aria-hidden="true" data-testid="timeline" data-finished={finished}>
          <span className="absolute inset-x-0 top-1/2 h-px bg-muted" />
          {seconds.map((part, i) => (
            <Bar key={part.start} part={part} index={i} picked={picked === i} pick={() => setPicked(i)} />
          ))}
        </div>
        <div className="col-start-2 mt-2 flex justify-between gap-3 font-mono text-xs text-muted" aria-hidden="true">
          <span>0 s</span>
          <span className="text-ink">
            {shown &&
              `${time(shown.start)} to ${time(shown.start + shown.seconds)}: ${WORD[shown.verdict]}, score ${shown.score.toFixed(1)}`}
          </span>
          <span>{time(covered)}</span>
        </div>
      </div>
      {result.seconds - covered > 0.05 && (
        <p className="mt-2 text-sm text-muted">
          The last {time(result.seconds - covered)} were too short to judge on their own.
        </p>
      )}
      <Numbers parts={parts} />
    </figure>
  );
}

function Bar({ part, index, picked, pick }: { part: Part; index: number; picked: boolean; pick: () => void }) {
  const lean = part.fakeScore - 0.5; // -0.5 (real) to 0.5 (fake)
  const height = Math.max(3, Math.abs(lean) * 100);
  return (
    <div
      data-verdict={part.verdict}
      onPointerEnter={pick}
      onPointerDown={pick}
      className={`relative h-full min-w-0 px-px ${picked ? "bg-raised" : ""}`}
      style={{ flexGrow: part.seconds, flexBasis: 0 }}
    >
      <m.span
        className={`absolute inset-x-px ${lean > 0 ? "bottom-1/2 rounded-t-sm" : "top-1/2 rounded-b-sm"} ${FILL[part.verdict]}`}
        initial={{ height: "0%" }}
        animate={{ height: `${height}%` }}
        transition={{ duration: 0.45, delay: Math.min(0.6, index * 0.03) }}
      />
    </div>
  );
}

/** The pieces that decide the verdict, as a table. */
function Numbers({ parts }: { parts: Part[] }) {
  return (
    <details className="mt-4 text-sm">
      <summary className="py-1 text-muted underline underline-offset-4">
        Show the {parts.length === 1 ? "score" : `${parts.length} scores`} behind the verdict
      </summary>
      <div className="mt-2 max-h-72 overflow-auto" tabIndex={0} role="region" aria-label="Scores">
        <table className="w-full text-left">
          <thead>
            <tr className="border-b border-line text-muted">
              <th scope="col" className="py-1.5 pr-3 font-medium">Piece</th>
              <th scope="col" className="py-1.5 pr-3 font-medium">Result</th>
              <th scope="col" className="py-1.5 pr-3 font-medium">Confidence</th>
              <th scope="col" className="py-1.5 font-medium">Score</th>
            </tr>
          </thead>
          <tbody className="font-mono text-xs">
            {parts.map((part) => (
              <tr key={part.start} className="border-b border-line">
                <td className="py-2 pr-3">
                  {time(part.start)} to {time(part.start + part.seconds)}
                </td>
                <td className="py-2 pr-3">{WORD[part.verdict]}</td>
                <td className="py-2 pr-3">
                  {part.verdict === "UNSURE"
                    ? "too close"
                    : confidenceLabel(Math.max(part.fakeScore, 1 - part.fakeScore))}
                </td>
                <td className="py-2">{part.score.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
