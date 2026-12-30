"use client";

import { m } from "framer-motion";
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
  const metric = METRICS.find((one) => one.key === key)!;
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
        {METRICS.map((one) => (
          <label
            key={one.key}
            className="rounded-lg border border-line px-4 py-2.5 text-sm text-muted transition-colors hover:text-ink has-checked:border-accent has-checked:text-ink has-focus-visible:outline-2 has-focus-visible:outline-accent"
          >
            <input
              type="radio"
              name="indian-metric"
              className="sr-only"
              checked={one.key === key}
              onChange={() => setKey(one.key)}
            />
            {one.title}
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

const checks = (lab.versions.v2!.recordings ?? []).filter((r) => r.processing === "processed");

/** Real voices in the same languages from two collections: only one of them causes trouble. */
export function RecordingCheck() {
  const names = [...new Set(checks.map((r) => r.language))];
  if (!names.length) return null;
  return (
    <div className="card p-6 md:p-8">
      <div className="grid gap-x-12 gap-y-6 lg:grid-cols-2">
        {names.map((language) => (
          <div key={language}>
            <h4 className="mb-2 font-medium">{language}</h4>
            {checks
              .filter((r) => r.language === language)
              .map((r) => (
                <div key={r.source} className="grid grid-cols-[4.5rem_1fr_3.5rem] items-center gap-3 py-1">
                  <span className="text-sm text-muted">{r.source}</span>
                  <span className="relative block h-3 rounded-r-sm bg-raised">
                    <m.span
                      title={`95% range: ${percent(r.low, 0)} to ${percent(r.high, 0)}`}
                      className="absolute inset-y-0 left-0 min-w-0.5 rounded-r-sm bg-accent"
                      initial={{ width: "0%" }}
                      whileInView={{ width: `${r.false_alarm_rate * 100}%` }}
                      viewport={{ once: true }}
                      transition={{ duration: 0.6 }}
                    />
                  </span>
                  <span className="text-right font-mono text-sm">{percent(r.false_alarm_rate, 0)}</span>
                </div>
              ))}
          </div>
        ))}
      </div>
    </div>
  );
}
