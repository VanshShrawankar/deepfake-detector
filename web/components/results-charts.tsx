"use client";

import { m } from "framer-motion";
import { useState } from "react";
import { count, isTraining, LIVE, nameOf, outOf100, percent, results, VERSIONS, type Test, type VersionId } from "@/lib/results";
import { RateBar } from "./rate-bar";

const range = (test: Test, v: VersionId): [number, number] | null => {
  const found = test[v];
  return found?.eerLow != null && found.eerHigh != null ? [found.eerLow, found.eerHigh] : null;
};

/** Error rate on each test set, one bar per version. */
export function TestSets({ stacked = false }: { stacked?: boolean }) {
  return (
    <div className={`grid gap-5 ${stacked ? "" : "lg:grid-cols-3"}`}>
      {results.tests.map((test) => (
        <article key={test.id} className="card flex flex-col p-6">
          <h3 className="text-xl font-semibold">{test.title}</h3>
          <p className="mt-2 mb-6 text-muted">{test.about}</p>
          <div className="mt-auto space-y-3">
            {VERSIONS.map((v) => (
              <RateBar key={v} version={v} value={test[v]?.eer ?? null} max={0.5} range={range(test, v)} training={isTraining(v)} />
            ))}
            <div className="grid grid-cols-[1.75rem_1fr_4.5rem] gap-3 text-xs text-muted" aria-hidden="true">
              <span />
              <span className="relative h-4">
                <span className="absolute left-0">0%</span>
                <span className="absolute left-1/2 -translate-x-1/2">25%</span>
                <span className="absolute right-0">50%</span>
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

const DOT = { v1: "bg-v1", v2: "bg-accent", v3: "bg-v3" };
const TOP = 0.25; // the axis of the overview ends here
const done = VERSIONS.filter((v) => !isTraining(v));

/** All kinds of damage at a glance. Picking a row shows its details. */
export function RobustnessExplorer() {
  const [id, setId] = useState("gsm_8k");
  const { robustness } = results;
  const chosen = robustness.find((c) => c.id === id) ?? robustness[0];
  const shown = chosen[LIVE];
  const at = (share: number) => `${Math.min(1, share / TOP) * 100}%`;

  return (
    <div className="card grid overflow-hidden lg:grid-cols-[1.35fr_1fr]">
      <fieldset className="min-w-0 border-line p-4 max-lg:border-b sm:p-6 lg:border-r">
        <legend className="sr-only">What happens to the sound</legend>
        <div className="mb-3 flex flex-wrap items-center justify-between gap-x-6 gap-y-2 px-3 text-sm text-muted">
          <span>Error rate (EER), lower is better</span>
          <span className="flex gap-4 font-mono text-xs">
            {VERSIONS.map((v) => (
              <span key={v} className="flex items-center gap-1.5">
                <span className={`size-2.5 rounded-full ${DOT[v]} ${isTraining(v) ? "opacity-40" : ""}`} aria-hidden="true" />
                {v}
                {isTraining(v) && " training"}
              </span>
            ))}
          </span>
        </div>
        {robustness.map((condition) => {
          const values = done.flatMap((v) => (condition[v] ? [condition[v].eer] : []));
          return (
            <label
              key={condition.id}
              className="grid grid-cols-1 items-center gap-x-4 rounded-lg px-3 py-2 text-sm text-muted transition-colors hover:text-ink has-checked:bg-raised has-checked:text-ink sm:grid-cols-[11rem_1fr] sm:py-2.5"
            >
              <input
                type="radio"
                name="condition"
                value={condition.id}
                checked={condition.id === chosen.id}
                onChange={() => setId(condition.id)}
                className="sr-only"
              />
              <span>{condition.title}</span>
              <span className="relative mx-1.5 block h-5" aria-hidden="true">
                <span className="absolute inset-x-0 top-1/2 h-px bg-line" />
                {values.length > 1 && (
                  <m.span
                    className="absolute top-1/2 h-0.5 origin-left -translate-y-1/2 bg-edge"
                    style={{ left: at(Math.min(...values)), width: `calc(${at(Math.max(...values))} - ${at(Math.min(...values))})` }}
                    initial={{ scaleX: 0 }}
                    whileInView={{ scaleX: 1 }}
                    viewport={{ once: true }}
                  />
                )}
                {done.map(
                  (v) =>
                    condition[v] && (
                      <span
                        key={v}
                        className={`absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-surface ${DOT[v]}`}
                        style={{ left: at(condition[v].eer) }}
                      />
                    ),
                )}
              </span>
            </label>
          );
        })}
        <div className="mt-1 grid px-3 sm:grid-cols-[11rem_1fr] sm:gap-x-4" aria-hidden="true">
          <span className="mx-1.5 flex justify-between font-mono text-xs text-muted sm:col-start-2">
            {[0, 5, 10, 15, 20, 25].map((tick) => (
              <span key={tick} className="w-0 text-center">
                <span className="-ml-3 inline-block w-6">{tick}%</span>
              </span>
            ))}
          </span>
        </div>
      </fieldset>
      <div className="min-w-0 p-6 md:p-8">
        <h4 className="font-display text-heading font-semibold">{chosen.title}</h4>
        <p className="mt-1 text-muted">{chosen.about}</p>
        <div className="mt-7 space-y-6">
          {METRICS.map(({ key, title, max }) => (
            <div key={key}>
              <p className="mb-2 font-medium">{title}</p>
              <div className="space-y-2">
                {VERSIONS.map((v) => (
                  <RateBar key={v} version={v} value={chosen[v]?.[key] ?? null} max={max} training={isTraining(v)} />
                ))}
              </div>
            </div>
          ))}
        </div>
        {shown && (
          <p className="mt-7 border-t border-line pt-5" aria-live="polite">
            Out of 100 fakes, {nameOf(LIVE)} misses <strong>{outOf100(shown.missedFakes)}</strong>. Out of 100 real
            voices, it calls <strong>{outOf100(shown.falseAlarms)}</strong> fake.
          </p>
        )}
      </div>
    </div>
  );
}

/** Every number behind the charts. */
export function AllNumbers() {
  const versions = done;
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
