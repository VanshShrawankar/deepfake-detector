"use client";

import { useState } from "react";
import { LAB_VERSIONS, lab, v3Done } from "@/lib/lab";
import { count, outOf100, percent } from "@/lib/results";
import { RateBar } from "./rate-bar";

const METRICS = [
  { key: "eer", title: "Error rate (EER)", max: 0.5 },
  { key: "missedFakes", title: "Fakes missed", max: 1 },
  { key: "falseAlarms", title: "Real voices called fake", max: 1 },
] as const;
const groups = lab.versions.v2!.indian.groups;
const languages = Object.keys(groups).filter((g) => g.startsWith("language:"));
const tools = Object.keys(groups).filter((g) => g.startsWith("tool:"));

/** Results per language and per cloning tool, for one measure at a time. */
export function IndianVoices() {
  const [key, setKey] = useState<(typeof METRICS)[number]["key"]>("eer");
  const metric = METRICS.find((m) => m.key === key)!;
  const newest = lab.versions[v3Done ? "v3" : "v2"]!.indian.groups.all;
  const rows = (names: string[]) =>
    names.map((group) => (
      <div key={group}>
        <h4 className="font-medium">
          {lab.groups[group]}
          <span className="ml-2 font-mono text-xs font-normal text-muted">
            {count(groups[group].real)} real, {count(groups[group].fake)} fake
          </span>
        </h4>
        <div className="mt-2 space-y-2">
          {LAB_VERSIONS.map((v) => {
            const found = lab.versions[v]!.indian.groups[group];
            return (
              <RateBar
                key={v}
                version={v}
                value={found?.[key] ?? null}
                max={metric.max}
                range={key === "eer" && found?.eerLow != null && found.eerHigh != null ? [found.eerLow, found.eerHigh] : null}
              />
            );
          })}
        </div>
      </div>
    ));

  return (
    <div className="card p-6 md:p-8">
      <fieldset className="flex flex-wrap gap-2">
        <legend className="sr-only">What to show</legend>
        {METRICS.map((m) => (
          <label
            key={m.key}
            className="rounded-lg border border-line px-4 py-2.5 text-sm text-muted transition-colors hover:text-ink has-checked:border-accent has-checked:text-ink has-focus-visible:outline-2 has-focus-visible:outline-accent"
          >
            <input
              type="radio"
              name="indian-metric"
              className="sr-only"
              checked={m.key === key}
              onChange={() => setKey(m.key)}
            />
            {m.title}
          </label>
        ))}
      </fieldset>
      <div className="mt-8 grid gap-x-12 gap-y-10 lg:grid-cols-2">
        <div>
          <h3 className="mb-5 text-xl font-semibold">By language</h3>
          <div className="space-y-5">{rows(languages)}</div>
        </div>
        <div>
          <h3 className="mb-5 text-xl font-semibold">By cloning tool</h3>
          <div className="space-y-5">{rows(tools)}</div>
          <p className="mt-8 border-t border-line pt-5">
            Across all {count(newest.real + newest.fake)} clips, it misses{" "}
            <strong>{outOf100(newest.missedFakes)}</strong> of 100 fakes and calls{" "}
            <strong>{outOf100(newest.falseAlarms)}</strong> of 100 real voices fake. The overall error rate is{" "}
            {percent(newest.eer)}.
          </p>
        </div>
      </div>
    </div>
  );
}
