"use client";

import { useState } from "react";
import { LAB_VERSIONS, lab } from "@/lib/lab";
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
            className="chip"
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
          <ul className="mt-8 space-y-3 border-t border-line pt-5">
            {LAB_VERSIONS.map((v) => {
              const all = lab.versions[v]!.indian.groups.all;
              return (
                <li key={v}>
                  Version {v.slice(1)} misses <strong>{outOf100(all.missedFakes)}</strong> of 100 fakes and calls{" "}
                  <strong>{outOf100(all.falseAlarms)}</strong> of 100 real voices fake. Overall error rate:{" "}
                  {percent(all.eer)}.
                </li>
              );
            })}
          </ul>
        </div>
      </div>
    </div>
  );
}

const checksOf = (v: (typeof LAB_VERSIONS)[number]) =>
  (lab.versions[v]!.recordings ?? []).filter((r) => r.processing === "processed");

/** Real voices in the same languages from two collections. */
export function RecordingCheck() {
  const languageNames = [...new Set(checksOf("v2").map((r) => r.language))];
  if (!languageNames.length) return null;
  return (
    <div className="card grid gap-x-12 gap-y-10 p-6 md:p-8 lg:grid-cols-2">
      {languageNames.map((language) => (
        <div key={language}>
          <h4 className="mb-3 font-medium">{language}</h4>
          <div className="space-y-4">
            {(["FLEURS", "OpenSLR"] as const).map((source) => (
              <div key={source}>
                <p className="mb-1.5 text-sm text-muted">{source}</p>
                <div className="space-y-1.5">
                  {LAB_VERSIONS.map((v) => {
                    const found = checksOf(v).find((r) => r.language === language && r.source === source);
                    return (
                      <RateBar
                        key={v}
                        version={v}
                        value={found?.false_alarm_rate ?? null}
                        max={1}
                        range={found ? [found.low, found.high] : null}
                      />
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}
