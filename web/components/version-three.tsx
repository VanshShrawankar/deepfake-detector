import { type Check, lab } from "@/lib/lab";
import { count, percent } from "@/lib/results";
import { RateBar } from "./rate-bar";

const NAMES: Record<string, string> = {
  "Indian voices": "Indian voices: lower error rate",
  asvspoof2019_la_eval: "ASVspoof 2019: at most 0.5 points worse",
  in_the_wild_test: "In-the-Wild: at most 0.5 points worse",
  generated_fakes_test: "My 2026 fakes: at most 0.5 points worse",
  "Attack pgd, fake to real": "Standard attack passes a fake off as real less often",
  "Attack pgd, real to fake": "Standard attack makes a real voice look fake less often",
  "Attack eot, fake to real": "Stronger attack passes a fake off as real less often",
  "Attack eot, real to fake": "Stronger attack makes a real voice look fake less often",
};
const nameOf = (check: Check) => NAMES[check.check.split(":")[0]] ?? check.check;

/** The rule for replacing version 2, check by check. */
export function ReleaseRule() {
  if (!lab.gate) return null;
  return (
    <div className="card overflow-x-auto p-2 sm:p-4" tabIndex={0} role="region" aria-label="The release rule">
      <table className="w-full text-left">
        <thead className="text-sm text-muted">
          <tr className="border-b border-line">
            <th scope="col" className="px-3 py-3 font-medium sm:px-4">Version 3 must have</th>
            <th scope="col" className="px-3 py-3 text-right font-medium sm:px-4">v2</th>
            <th scope="col" className="px-3 py-3 text-right font-medium sm:px-4">v3</th>
            <th scope="col" className="px-3 py-3 font-medium sm:px-4">Result</th>
          </tr>
        </thead>
        <tbody>
          {lab.gate.checks.map((check) => (
            <tr key={check.check} className={`border-b border-line last:border-0 ${check.passed ? "" : "bg-fake/10"}`}>
              <th scope="row" className="px-3 py-3 font-normal sm:px-4">{nameOf(check)}</th>
              <td className="px-3 py-3 text-right font-mono text-sm sm:px-4">{percent(check.old)}</td>
              <td className="px-3 py-3 text-right font-mono text-sm sm:px-4">{percent(check.new)}</td>
              <td className={`px-3 py-3 font-medium sm:px-4 ${check.passed ? "text-real" : "text-fake"}`}>
                {check.passed ? "passed" : "failed"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Where version 3 improved: on recordings like those it trained on. */
export function BySource() {
  const old = lab.versions.v2!.sources?.filter((s) => s.tool === "all");
  const newer = lab.versions.v3?.sources;
  if (!old || !newer) return null;
  return (
    <div className="grid gap-5 lg:grid-cols-3">
      {old.map((before) => {
        const after = newer.find((s) => s.source === before.source && s.tool === "all")!;
        return (
          <article key={before.source} className="card flex flex-col p-6">
            <h4 className="font-display text-xl font-semibold">{before.title}</h4>
            <p className="mt-2 mb-6 text-muted">
              {before.trainedByV3
                ? "Version 3 trained on other speakers from this collection."
                : "Version 3 never trained on this collection."}
            </p>
            <div className="mt-auto space-y-3">
              <RateBar version="v2" value={before.eer} max={0.5} />
              <RateBar version="v3" value={after.eer} max={0.5} />
            </div>
            <p className="mt-4 text-sm text-muted">
              {count(before.real)} real, {count(before.fake)} fake clips. Version 3 misses {percent(after.missedFakes, 0)} of
              these fakes.
            </p>
          </article>
        );
      })}
    </div>
  );
}
