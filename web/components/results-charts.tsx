"use client";

import { useState } from "react";
import { count, outOf100, percent, results, v2Done, VERSIONS, type Test } from "@/lib/results";
import { RateBar } from "./rate-bar";

const range = (test: Test, v: "v1" | "v2"): [number, number] | null => {
  const found = test[v];
  return found?.eerLow != null && found.eerHigh != null ? [found.eerLow, found.eerHigh] : null;
};

/** Error rate on each test set, version 1 next to version 2. */
export function TestSets({ stacked = false }: { stacked?: boolean }) {
  return (
    <div className={`grid gap-5 ${stacked ? "" : "lg:grid-cols-3"}`}>
      {results.tests.map((test) => (
        <article key={test.id} className="card flex flex-col p-6">
          <h3 className="text-xl font-semibold">{test.title}</h3>
          <p className="mt-2 mb-6 text-muted">{test.about}</p>
          <div className="mt-auto space-y-3">
            {VERSIONS.map((v) => (
              <RateBar key={v} version={v} value={test[v]?.eer ?? null} max={0.5} range={range(test, v)} training={!v2Done} />
            ))}
            <div className="grid grid-cols-[1.75rem_1fr_4.5rem] gap-3 text-xs text-muted" aria-hidden="true">
              <span />
              <span className="flex justify-between">
                <span>perfect</span>
                <span>guessing</span>
              </span>
            </div>
          </div>
          {test.v1 && (
            <p className="mt-4 font-mono text-xs text-muted">
              {count(test.v1.real)} real, {count(test.v1.fake)} fake clips
            </p>
          )}
        </article>
      ))}
    </div>
  );
}

const METRICS = [
  { key: "eer", title: "Error rate (EER)", max: 0.5 },
  { key: "missedFakes", title: "Fakes missed", max: 1 },
  { key: "falseAlarms", title: "Real voices called fake", max: 1 },
] as const;

/** Pick what happens to the sound, and see what that does to each version. */
export function RobustnessExplorer() {
  const [id, setId] = useState("gsm_8k");
  const { robustness } = results;
  const chosen = robustness.find((c) => c.id === id) ?? robustness[0];
  const newest = v2Done && chosen.v2 ? "v2" : "v1";
  const shown = chosen[newest];

  return (
    <div className="card grid overflow-hidden lg:grid-cols-[20rem_1fr]">
      <fieldset className="border-line p-4 max-lg:border-b lg:border-r">
        <legend className="sr-only">What happens to the sound</legend>
        <div className="grid grid-cols-2 gap-1 lg:grid-cols-1">
          {robustness.map((condition) => (
            <label
              key={condition.id}
              className="rounded-lg px-3 py-2.5 text-sm text-muted transition-colors hover:text-ink has-checked:bg-raised has-checked:text-ink has-checked:shadow-[inset_2px_0_0_var(--color-accent)] sm:text-base"
            >
              <input
                type="radio"
                name="condition"
                value={condition.id}
                checked={condition.id === chosen.id}
                onChange={() => setId(condition.id)}
                className="sr-only"
              />
              {condition.title}
            </label>
          ))}
        </div>
      </fieldset>
      <div className="p-6 md:p-8">
        <h4 className="font-display text-2xl font-semibold">{chosen.title}</h4>
        <p className="mt-1 text-muted">{chosen.about}</p>
        <div className="mt-8 space-y-7">
          {METRICS.map(({ key, title, max }) => (
            <div key={key}>
              <p className="mb-2 font-medium">{title}</p>
              <div className="space-y-2">
                {VERSIONS.map((v) => (
                  <RateBar key={v} version={v} value={chosen[v]?.[key] ?? null} max={max} training={!v2Done} />
                ))}
              </div>
            </div>
          ))}
        </div>
        {shown && (
          <p className="mt-8 border-t border-line pt-5" aria-live="polite">
            Out of 100 fakes, {newest === "v1" ? "version 1" : "version 2"} misses{" "}
            <strong>{outOf100(shown.missedFakes)}</strong>. Out of 100 real voices, it calls{" "}
            <strong>{outOf100(shown.falseAlarms)}</strong> fake.
          </p>
        )}
      </div>
    </div>
  );
}

/** Every number behind the charts. */
export function AllNumbers() {
  const versions = VERSIONS.filter((v) => results.versions[v].status === "done");
  return (
    <details>
      <summary className="py-2 text-muted underline underline-offset-4">Show every number as a table</summary>
      <div className="mt-4 overflow-x-auto" tabIndex={0} role="region" aria-label="All results">
        <table className="w-full min-w-xl text-left">
          <thead className="text-sm text-muted">
            <tr className="border-b border-line">
              {["Test", "Version", "EER", "Fakes missed", "Real called fake", "Unsure"].map((h) => (
                <th key={h} scope="col" className="py-2 pr-4 font-medium">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {[...results.tests, ...results.robustness].flatMap((test) =>
              versions.map((v) => {
                const found = test[v];
                return (
                  found && (
                    <tr key={test.id + v} className="border-b border-line">
                      <th scope="row" className="py-2 pr-4 font-normal">{test.title}</th>
                      <td className="py-2 pr-4 font-mono text-sm">{v}</td>
                      {[found.eer, found.missedFakes, found.falseAlarms].map((share, i) => (
                        <td key={i} className="py-2 pr-4 font-mono text-sm">{percent(share, 2)}</td>
                      ))}
                      <td className="py-2 font-mono text-sm">
                        {v === "v1" ? "none" : percent(found.unsure ?? 0, 2)}
                      </td>
                    </tr>
                  )
                );
              }),
            )}
          </tbody>
        </table>
      </div>
    </details>
  );
}
