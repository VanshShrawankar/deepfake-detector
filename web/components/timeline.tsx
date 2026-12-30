import type { Part } from "@/lib/detector";
import { confidenceLabel } from "@/lib/explain";

const FILL = { REAL: "bg-real", FAKE: "bg-fake", UNSURE: "bg-muted" };
const WORD = { REAL: "real", FAKE: "fake", UNSURE: "unsure" };

const time = (seconds: number) => `${seconds.toFixed(1)} s`;

/** One bar per piece of the clip: above the line leans fake, below it leans real. */
export function Timeline({ parts, seconds }: { parts: Part[]; seconds: number }) {
  const covered = parts[parts.length - 1].start + parts[parts.length - 1].seconds;
  return (
    <figure>
      <figcaption className="mb-3">
        <h3 className="text-lg font-semibold">Through the clip</h3>
        <p className="text-sm text-muted">
          Each bar is one piece of about 4 seconds. Up leans fake, down leans real.
        </p>
      </figcaption>
      <div className="grid grid-cols-[auto_1fr] gap-x-3">
        <div className="flex h-40 flex-col justify-between text-sm text-muted" aria-hidden="true">
          <span>Fake</span>
          <span>Cutoff</span>
          <span>Real</span>
        </div>
        <div className="relative flex h-40 gap-0.5" aria-hidden="true">
          <span className="absolute inset-x-0 top-1/2 h-px bg-muted" />
          {parts.map((part) => {
            const lean = part.fakeScore - 0.5; // -0.5 (real) to 0.5 (fake)
            const height = Math.max(1.5, Math.abs(lean) * 100);
            return (
              <div
                key={part.start}
                data-verdict={part.verdict}
                className="group relative min-w-1"
                style={{ flexGrow: part.seconds, flexBasis: 0 }}
              >
                <span
                  className={`absolute inset-x-0 ${lean > 0 ? "rounded-t" : "rounded-b"} ${FILL[part.verdict]}`}
                  style={
                    lean > 0
                      ? { bottom: "50%", height: `${height}%` }
                      : { top: "50%", height: `${height}%` }
                  }
                />
                <span className="pointer-events-none absolute bottom-full left-1/2 z-10 mb-1 hidden -translate-x-1/2 rounded-md bg-ink px-2 py-1 text-xs whitespace-nowrap text-page group-hover:block">
                  {time(part.start)} to {time(part.start + part.seconds)}: {WORD[part.verdict]}
                </span>
              </div>
            );
          })}
        </div>
        <div className="col-start-2 mt-1 flex justify-between text-sm text-muted tabular-nums" aria-hidden="true">
          <span>0 s</span>
          <span>{time(covered)}</span>
        </div>
      </div>
      {seconds - covered > 0.05 && (
        <p className="mt-1 text-sm text-muted">
          The last {time(seconds - covered)} were too short to judge on their own.
        </p>
      )}
      <details className="mt-3 text-sm">
        <summary className="text-muted underline underline-offset-4">Show the numbers</summary>
        <div className="mt-2 max-h-72 overflow-auto">
          <table className="w-full text-left tabular-nums">
            <thead>
              <tr className="border-b border-line text-muted">
                <th scope="col" className="py-1.5 pr-3 font-medium">Piece</th>
                <th scope="col" className="py-1.5 pr-3 font-medium">Result</th>
                <th scope="col" className="py-1.5 pr-3 font-medium">Confidence</th>
                <th scope="col" className="py-1.5 font-medium">Raw score</th>
              </tr>
            </thead>
            <tbody>
              {parts.map((part) => (
                <tr key={part.start} className="border-b border-line">
                  <td className="py-1.5 pr-3">
                    {time(part.start)} to {time(part.start + part.seconds)}
                  </td>
                  <td className="py-1.5 pr-3">{WORD[part.verdict]}</td>
                  <td className="py-1.5 pr-3">
                    {part.verdict === "UNSURE"
                      ? "too close"
                      : confidenceLabel(Math.max(part.fakeScore, 1 - part.fakeScore))}
                  </td>
                  <td className="py-1.5">{part.score.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}
