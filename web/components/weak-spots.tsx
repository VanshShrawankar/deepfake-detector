"use client";

import { useState } from "react";
import { count, percent } from "@/lib/results";
import {
  attack,
  compared,
  indian,
  LABEL,
  type Numbers,
  outside,
  WEAK_VERSIONS,
  weak,
  type WeakVersion,
} from "@/lib/weakspots";
import { RateBar } from "./rate-bar";

const METRICS = [
  { key: "eer", title: "Error rate (EER)", max: 0.5 },
  { key: "missedFakes", title: "Fakes missed", max: 1 },
  { key: "falseAlarms", title: "Real voices called fake", max: 1 },
] as const;
type Metric = (typeof METRICS)[number]["key"];

const rangeOf = (n: Numbers | undefined, key: Metric): [number, number] | null => {
  const [low, high] = key === "eer" ? [n?.eerLow, n?.eerHigh] : [n?.[`${key}Low`], n?.[`${key}High`]];
  return low != null && high != null ? [low, high] : null;
};

function Bars({ rows, metric }: { rows: (Numbers | undefined)[]; metric: (typeof METRICS)[number] }) {
  return (
    <div className="mt-2 space-y-2">
      {WEAK_VERSIONS.map((v, i) => (
        <RateBar key={v} version={v} value={rows[i]?.[metric.key] ?? null} max={metric.max} range={rangeOf(rows[i], metric.key)} />
      ))}
    </div>
  );
}

function MetricPicker({ value, onChange, name }: { value: Metric; onChange: (m: Metric) => void; name: string }) {
  return (
    <fieldset className="flex flex-wrap gap-2">
      <legend className="sr-only">What to show</legend>
      {METRICS.map((m) => (
        <label key={m.key} className="chip">
          <input type="radio" name={name} className="sr-only" checked={m.key === value} onChange={() => onChange(m.key)} />
          {m.title}
        </label>
      ))}
    </fieldset>
  );
}

const counts = (n: Numbers | undefined) =>
  n ? `${count(n.speakers)} speakers, ${count(n.real)} real, ${count(n.fake)} fake` : "";

/** Test sets that no version ever trained on or chose a cutoff with. */
export function OutsideBenchmarks() {
  const [key, setKey] = useState<Metric>("eer");
  const metric = METRICS.find((m) => m.key === key)!;
  const parts = [
    { benchmark: "mlaad_tiny_en", part: "all", title: "MLAAD, English: 64 text-to-speech tools", note: "The benchmark in the release rule." },
    { benchmark: "mlaad_tiny_en", part: "tools no version trained on", title: "MLAAD, English: only tools no version trained on", note: "" },
    { benchmark: "mlaad_tiny_de", part: "all", title: "MLAAD, German", note: "A language no version trained on." },
    { benchmark: "commercial_tts", part: "all", title: "Commercial voices", note: "ElevenLabs, Amazon Polly and four more." },
  ].filter((p) => outside(p.benchmark, p.part, "v2"));
  const lecturers = WEAK_VERSIONS.map((v) => outside("indian_lectures", "all", v));
  if (!parts.length) return null;
  return (
    <div className="card p-6 md:p-8">
      <MetricPicker value={key} onChange={setKey} name="weak-outside-metric" />
      <div className="mt-8 grid gap-10 md:grid-cols-2">
        {parts.map((p) => {
          const rows = WEAK_VERSIONS.map((v) => outside(p.benchmark, p.part, v));
          return (
            <div key={`${p.benchmark}-${p.part}`}>
              <h4 className="font-medium">{p.title}</h4>
              <p className="text-sm text-muted">
                {p.note} <span className="font-mono text-xs">{counts(rows[0])}</span>
              </p>
              <Bars rows={rows} metric={metric} />
            </div>
          );
        })}
      </div>
      {lecturers[0] && (
        <div className="mt-10 border-t border-line pt-8">
          <h4 className="font-medium">Indian lecturers, real voices only: how many are called fake</h4>
          <p className="text-sm text-muted">
            One clip each from {count(lecturers[0].real)} lecturers on NPTEL. Nobody here was cloned.
          </p>
          <Bars rows={lecturers} metric={METRICS[2]} />
        </div>
      )}
      <p className="mt-8 text-sm text-muted">
        The thin line on a bar is the 95% range, redrawing whole speakers. MLAAD&apos;s real clips come from a few
        audiobook readers, so its ranges are wide. Missed fakes and false alarms use each version&apos;s own cutoff.
      </p>
    </div>
  );
}

const INDIAN_GROUPS = [
  ["Everything", ["Everything (rule a1)", "Indian English", "Indian languages"]],
  ["Kind of fake", ["Fakes by voice conversion", "Fakes by text-to-speech"]],
  ["Recording collection", ["Collection: openslr", "Collection: arctic", "Collection: saa", "Collection: l2arctic", "Collection: fleurs"]],
  ["Cloning tool", ["Tool: knnvc", "Tool: openvoice", "Tool: xtts", "Tool: mms", "Tool: chatterbox", "Tool: piper"]],
] as const;

/** Both Indian sets, test speakers only, split every way the weak spots need. */
export function IndianBreakdown() {
  const [key, setKey] = useState<Metric>("eer");
  const metric = METRICS.find((m) => m.key === key)!;
  return (
    <div className="card p-6 md:p-8">
      <MetricPicker value={key} onChange={setKey} name="weak-indian-metric" />
      <div className="mt-8 space-y-12">
        {INDIAN_GROUPS.map(([heading, names]) => {
          const present = names.filter((n) => indian(n, "v2"));
          if (!present.length) return null;
          return (
            <div key={heading}>
              <h4 className="text-xl font-semibold">{heading}</h4>
              <div className="mt-5 grid gap-8 md:grid-cols-2">
                {present.map((name) => {
                  const rows = WEAK_VERSIONS.map((v) => indian(name, v));
                  return (
                    <div key={name}>
                      <h5 className="font-medium">
                        {rows[0]!.title}
                        {rows[1]?.trainedOnIt && (
                          <span className="ml-2 rounded-sm bg-v3/15 px-1.5 py-0.5 text-xs text-v3">v3 trained on it</span>
                        )}
                      </h5>
                      <p className="font-mono text-xs text-muted">{counts(rows[0])}</p>
                      <Bars rows={rows} metric={metric} />
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
      <p className="mt-8 text-sm text-muted">
        A tool&apos;s row compares its fakes with all real clips. FLEURS names no speakers, so its range treats every
        clip as its own speaker and is too narrow. Chatterbox and Piper were never used in training.
      </p>
    </div>
  );
}

const CHANNELS = [
  ["none", "Straight from the attacker"],
  ["mp3", "After MP3"],
  ["opus", "After a voice note (Opus)"],
  ["gsm", "After a 2G phone call"],
  ["g711_alaw", "After a landline call"],
] as const;

/** The 500 + 500 clip attack, averaged over four loudness levels, with and without the input defence. */
export function AttackTable() {
  const rows = CHANNELS.filter(([after]) => attack("v2", false, "fakeToReal", after));
  if (!rows.length) return null;
  const cell = (v: WeakVersion, defended: boolean, direction: "fakeToReal" | "realToFake", after: string) => {
    const found = attack(v, defended, direction, after);
    return found ? percent(found.mean, 0) : "n/a";
  };
  const clips = (direction: "fakeToReal" | "realToFake") =>
    WEAK_VERSIONS.map((v) => `${count(attack(v, false, direction, "none")?.clips ?? 0)} (${LABEL[v]})`).join(", ");
  const defendedClips = attack("v2", true, "fakeToReal", "none")?.clips;
  const defendedReal = attack("v2", true, "realToFake", "none")?.clips;
  return (
    <div className="card overflow-x-auto p-2 sm:p-4" tabIndex={0} role="region" aria-label="Attack results">
      <table className="w-full min-w-[44rem] text-left">
        <caption className="px-3 pb-3 text-left text-sm text-muted sm:px-4">
          Share of clips whose correct verdict flipped, averaged over 60, 50, 40 and 30 dB (version 3: 60, 50 and
          40 dB only). Out of 500 fakes and 500 real clips, counting those each version got right before the attack:
          fakes {clips("fakeToReal")}; real clips {clips("realToFake")}.
        </caption>
        <thead className="text-sm text-muted">
          <tr className="border-b border-line">
            <th scope="col" rowSpan={2} className="px-3 py-3 align-bottom font-medium sm:px-4">The attacked clip arrives</th>
            <th scope="colgroup" colSpan={3} className="px-3 pt-3 text-center font-medium sm:px-4">A fake passes as real</th>
            <th scope="colgroup" colSpan={3} className="px-3 pt-3 text-center font-medium sm:px-4">A real voice looks fake</th>
          </tr>
          <tr className="border-b border-line">
            {["fakeToReal", "realToFake"].flatMap((d) =>
              WEAK_VERSIONS.map((v) => (
                <th key={`${d}-${v}`} scope="col" className="px-3 py-2 text-right font-mono font-medium sm:px-4">{LABEL[v]}</th>
              )),
            )}
          </tr>
        </thead>
        <tbody>
          {rows.map(([after, title]) => (
            <tr key={after} className="border-b border-line last:border-0">
              <th scope="row" className="px-3 py-3 font-normal sm:px-4">{title}</th>
              {(["fakeToReal", "realToFake"] as const).flatMap((d) =>
                WEAK_VERSIONS.map((v) => (
                  <td key={`${d}-${v}`} className="px-3 py-3 text-right font-mono text-sm sm:px-4">{cell(v, false, d, after)}</td>
                )),
              )}
            </tr>
          ))}
          {defendedClips && (
            <tr className="bg-raised/60">
              <th scope="row" className="px-3 py-3 font-normal sm:px-4">
                With the input defence, attacked through it
                <span className="block text-xs text-muted">
                  v2 only: {count(defendedClips)} fakes and {count(defendedReal ?? 0)} real clips, a smaller test
                </span>
              </th>
              {(["fakeToReal", "realToFake"] as const).flatMap((d) =>
                WEAK_VERSIONS.map((v) => (
                  <td key={`def-${d}-${v}`} className="px-3 py-3 text-right font-mono text-sm sm:px-4">
                    {v === "v2" ? cell(v, true, d, "none") : ""}
                  </td>
                )),
              )}
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}

const TESTS: Record<string, string> = {
  asvspoof2019_la_eval: "ASVspoof 2019",
  in_the_wild_test: "In-the-Wild",
  generated_fakes_test: "My 2026 fakes",
  indian_voices_test: "Indian voices",
};

/** What the input defence costs on clean audio. */
export function DefenceCost() {
  const rows = weak.defence.filter((r) => r.version === "v2" && TESTS[r.test]);
  if (!rows.length) return null;
  return (
    <div className="card overflow-x-auto p-2 sm:p-4" tabIndex={0} role="region" aria-label="Cost of the defence">
      <table className="w-full min-w-[32rem] text-left">
        <caption className="px-3 pb-3 text-left text-sm text-muted sm:px-4">
          Version 2 on clean clips, with and without the defence ({rows[0].passes} random copies per clip, cutoff chosen
          again on validation clips).
        </caption>
        <thead className="text-sm text-muted">
          <tr className="border-b border-line">
            <th scope="col" className="px-3 py-3 font-medium sm:px-4">Test</th>
            <th scope="col" className="px-3 py-3 text-right font-medium sm:px-4">EER plain</th>
            <th scope="col" className="px-3 py-3 text-right font-medium sm:px-4">defended</th>
            <th scope="col" className="px-3 py-3 text-right font-medium sm:px-4">Real called fake, plain</th>
            <th scope="col" className="px-3 py-3 text-right font-medium sm:px-4">defended</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.test} className="border-b border-line last:border-0">
              <th scope="row" className="px-3 py-3 font-normal sm:px-4">
                {TESTS[r.test]}
                <span className="block font-mono text-xs text-muted">
                  {count(r.plain.real)} real, {count(r.plain.fake)} fake
                </span>
              </th>
              <td className="px-3 py-3 text-right font-mono text-sm sm:px-4">{percent(r.plain.eer)}</td>
              <td className="px-3 py-3 text-right font-mono text-sm sm:px-4">{percent(r.defended.eer)}</td>
              <td className="px-3 py-3 text-right font-mono text-sm sm:px-4">{percent(r.plain.falseAlarms)}</td>
              <td className="px-3 py-3 text-right font-mono text-sm sm:px-4">{percent(r.defended.falseAlarms)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const TEST_NAMES: Record<string, string> = {
  asvspoof2019_la_eval: "ASVspoof 2019 (eval)",
  in_the_wild_test: "In-the-Wild, 16 held-out speakers",
  generated_fakes_test: "My 2026 fakes",
  indian_voices_test: "Indian voices, first set",
  indian_more_test: "Indian voices, second set",
  robustness_clean: "ASVspoof sample, undamaged",
};
const damaged = (test: string) => test.replace("robustness_", "").replaceAll("_", " ");

/** Version 2 against version 3.1, on exactly the same clips. */
export function V31Comparison() {
  const tests = [...new Set((weak.comparison ?? []).map((r) => r.test))];
  if (!tests.length) return null;
  return (
    <div className="card overflow-x-auto p-2 sm:p-4" tabIndex={0} role="region" aria-label="Version 2 against version 3.1">
      <table className="w-full min-w-[46rem] text-left">
        <caption className="px-3 pb-3 text-left text-sm text-muted sm:px-4">
          Error rate (EER) with its 95% range, then missed fakes and real voices called fake at each version&apos;s own
          cutoff. Both versions saw the same clips.
        </caption>
        <thead className="text-sm text-muted">
          <tr className="border-b border-line">
            <th scope="col" className="px-3 py-3 font-medium sm:px-4">Test</th>
            <th scope="col" className="px-3 py-3 text-right font-medium sm:px-4">EER v2</th>
            <th scope="col" className="px-3 py-3 text-right font-medium sm:px-4">EER v3.1</th>
            <th scope="col" className="px-3 py-3 text-right font-medium sm:px-4">Missed fakes v2 / v3.1</th>
            <th scope="col" className="px-3 py-3 text-right font-medium sm:px-4">Real called fake v2 / v3.1</th>
          </tr>
        </thead>
        <tbody>
          {tests.map((test) => {
            const [a, b] = [compared(test, "v2"), compared(test, "v3_1")];
            if (!a || !b) return null;
            const range = (r: typeof a) =>
              r.eerLow != null && r.eerHigh != null ? ` [${percent(r.eerLow)}, ${percent(r.eerHigh)}]` : "";
            return (
              <tr key={test} className="border-b border-line last:border-0">
                <th scope="row" className="px-3 py-3 font-normal sm:px-4">
                  {TEST_NAMES[test] ?? `ASVspoof sample, ${damaged(test)}`}
                  <span className="block font-mono text-xs text-muted">{count(a.real)} real, {count(a.fake)} fake</span>
                </th>
                <td className="px-3 py-3 text-right font-mono text-sm sm:px-4">{percent(a.eer)}<span className="block text-xs text-muted">{range(a)}</span></td>
                <td className="px-3 py-3 text-right font-mono text-sm sm:px-4">{percent(b.eer)}<span className="block text-xs text-muted">{range(b)}</span></td>
                <td className="px-3 py-3 text-right font-mono text-sm sm:px-4">{percent(a.missedFakes)} / {percent(b.missedFakes)}</td>
                <td className="px-3 py-3 text-right font-mono text-sm sm:px-4">{percent(a.falseAlarms)} / {percent(b.falseAlarms)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const RULE_NAMES: Record<string, string> = {
  a1: "Indian voices, both sets: lower error rate",
  a2: "FLEURS, never trained on: lower error rate",
  b1: "Adaptive attack passes a fake as real less often",
  b2: "Adaptive attack makes a real voice look fake less often",
  c1: "ASVspoof 2019: at most 0.5 points worse",
  c2: "In-the-Wild held-out speakers: at most 0.5 points worse",
  c3: "My 2026 fakes: at most 0.5 points worse",
  c4: "MLAAD English (outside benchmark): at most 0.5 points worse",
};

/** RELEASE_RULE_V3_1.md, check by check. */
export function V31Rule() {
  if (!weak.gate) return null;
  return (
    <div className="card overflow-x-auto p-2 sm:p-4" tabIndex={0} role="region" aria-label="The release rule for version 3.1">
      <table className="w-full text-left">
        <thead className="text-sm text-muted">
          <tr className="border-b border-line">
            <th scope="col" className="px-3 py-3 font-medium sm:px-4">Version 3.1 must have</th>
            <th scope="col" className="px-3 py-3 text-right font-medium sm:px-4">v2</th>
            <th scope="col" className="px-3 py-3 text-right font-medium sm:px-4">v3.1</th>
            <th scope="col" className="px-3 py-3 font-medium sm:px-4">Result</th>
          </tr>
        </thead>
        <tbody>
          {weak.gate.checks.map((c) => (
            <tr key={c.check} className={`border-b border-line last:border-0 ${c.passed ? "" : "bg-fake/10"}`}>
              <th scope="row" className="px-3 py-3 font-normal sm:px-4">{RULE_NAMES[c.check] ?? c.name}</th>
              <td className="px-3 py-3 text-right font-mono text-sm sm:px-4">{c.old == null ? "n/a" : percent(c.old)}</td>
              <td className="px-3 py-3 text-right font-mono text-sm sm:px-4">{c.new == null ? "n/a" : percent(c.new)}</td>
              <td className={`px-3 py-3 font-medium sm:px-4 ${c.passed ? "text-real" : "text-fake"}`}>{c.passed ? "passed" : "failed"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
