"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { count, percent, results, VERSIONS, type Scores, type VersionId } from "@/lib/results";

const BINS = 56;
const LOW = -32; // scores outside are drawn in the first or last column
const HIGH = 32;
const options = [
  { label: "Test sets", tests: results.tests },
  { label: "Damaged audio", tests: results.robustness.filter((r) => r.id !== "clean") },
];

const share = (values: number[], test: (v: number) => boolean) => values.filter(test).length / values.length;

/** Heights from 0 to 1, from most real (left) to most fake (right). */
function histogram(values: number[]): number[] {
  const bins = Array<number>(BINS).fill(0);
  for (const v of values) {
    const at = Math.floor(((HIGH - v) / (HIGH - LOW)) * BINS);
    bins[Math.min(BINS - 1, Math.max(0, at))] += 1;
  }
  const top = Math.max(...bins);
  return bins.map((n) => n / top);
}

export function CutoffExplorer() {
  const box = useRef<HTMLDivElement>(null);
  const [scores, setScores] = useState<Scores | null>(null);
  const [failed, setFailed] = useState(false);
  const [testId, setTestId] = useState("asvspoof");
  const [version, setVersion] = useState<VersionId>(results.versions.v2.status === "done" ? "v2" : "v1");
  const settings = results.versions[version];
  const usual = settings.status === "done" ? settings.cutoff : 0;
  const [chosen, setChosen] = useState<number | null>(null); // null = the detector's own cutoff
  const cutoff = chosen ?? usual;

  useEffect(() => {
    // The scores are only fetched when someone scrolls this far.
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) return;
        observer.disconnect();
        fetch("/data/scores.json")
          .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
          .then(setScores)
          .catch(() => setFailed(true));
      },
      { rootMargin: "400px" },
    );
    if (box.current) observer.observe(box.current);
    return () => observer.disconnect();
  }, []);

  const data = scores?.[testId]?.[version];
  const bars = useMemo(() => data && { real: histogram(data.real), fake: histogram(data.fake) }, [data]);

  const missed = data ? share(data.fake, (s) => s > cutoff) : 0;
  const alarms = data ? share(data.real, (s) => s <= cutoff) : 0;
  const x = ((HIGH - cutoff) / (HIGH - LOW)) * 100;

  function balance() {
    if (!data) return;
    let best = usual;
    let gap = Infinity;
    for (let c = LOW; c <= HIGH; c += 0.1) {
      const difference = Math.abs(share(data.fake, (s) => s > c) - share(data.real, (s) => s <= c));
      if (difference < gap) [best, gap] = [c, difference];
    }
    setChosen(Number(best.toFixed(1)));
  }

  return (
    <div ref={box} className="card p-5 md:p-8">
      <div className="flex flex-wrap items-end gap-4">
        <label className="min-w-0 grow sm:max-w-xs">
          <span className="mb-1.5 block text-sm text-muted">Test clips</span>
          <select
            value={testId}
            onChange={(e) => setTestId(e.target.value)}
            className="h-12 w-full rounded-lg border border-line bg-raised px-3 text-base"
          >
            {options.map(({ label, tests }) => (
              <optgroup key={label} label={label}>
                {tests.map((t) => (
                  <option key={t.id} value={t.id}>{t.title}</option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
        <fieldset className="flex gap-1 rounded-lg border border-line p-1">
          <legend className="sr-only">Version of the detector</legend>
          {VERSIONS.map((v) => {
            const ready = results.versions[v].status === "done";
            return (
              <label key={v} className={`rounded-md px-4 py-2 font-mono text-sm has-checked:bg-raised has-checked:text-accent ${ready ? "" : "text-muted"}`}>
                <input
                  type="radio"
                  name="version"
                  className="sr-only"
                  disabled={!ready}
                  checked={version === v}
                  onChange={() => {
                    setVersion(v);
                    setChosen(null);
                  }}
                />
                {v}
                {!ready && " (training)"}
              </label>
            );
          })}
        </fieldset>
      </div>

      <div className="mt-8">
        <div className="flex justify-between text-sm text-muted">
          <span>Real voices (above)</span>
          <span>Bright = wrong side of the cutoff</span>
        </div>
        <div className="relative mt-2">
          <svg viewBox={`0 0 ${BINS * 10} 200`} preserveAspectRatio="none" className="h-52 w-full" aria-hidden="true">
            {bars &&
              bars.real.map((height, i) => {
                // A column's middle decides which side of the cutoff it is on.
                const saysFake = ((i + 0.5) / BINS) * 100 >= x;
                return (
                  <g key={i}>
                    <rect x={i * 10 + 1} width="8" y={98 - height * 94} height={height * 94}
                      className="fill-real transition-opacity" opacity={saysFake ? 1 : 0.3} />
                    <rect x={i * 10 + 1} width="8" y={102} height={bars.fake[i] * 94}
                      className="fill-fake transition-opacity" opacity={saysFake ? 0.3 : 1} />
                  </g>
                );
              })}
          </svg>
          <span className="absolute inset-y-0 w-0.5 -translate-x-1/2 bg-accent" style={{ left: `${x}%` }} aria-hidden="true" />
          {!data && (
            <p className="absolute inset-0 grid place-items-center text-muted">
              {failed ? "Couldn't load the scores. Reload the page to try again." : "Loading the scores…"}
            </p>
          )}
        </div>
        <p className="mt-2 text-sm text-muted">Fake voices (below)</p>

        <input
          type="range"
          className="slider mt-4"
          aria-label="Decision cutoff"
          aria-valuetext={`Cutoff ${cutoff.toFixed(1)}: misses ${percent(missed)} of fakes, calls ${percent(alarms)} of real voices fake`}
          min={-HIGH}
          max={-LOW}
          step={0.1}
          value={-cutoff}
          disabled={!data}
          onChange={(e) => setChosen(-Number(e.target.value))}
        />
        <div className="flex justify-between text-sm text-muted" aria-hidden="true">
          <span>Suspicious: calls more clips fake</span>
          <span className="text-right">Trusting: calls more clips real</span>
        </div>
      </div>

      <div className="mt-8 grid gap-8 md:grid-cols-2">
        <div>
          <dl className="grid grid-cols-2 gap-4">
            <div>
              <dt className="text-muted">Fakes missed</dt>
              <dd className="mt-1 font-mono text-4xl font-semibold" data-testid="missed">{data ? percent(missed) : "–"}</dd>
            </div>
            <div>
              <dt className="text-muted">False alarms</dt>
              <dd className="mt-1 font-mono text-4xl font-semibold" data-testid="alarms">{data ? percent(alarms) : "–"}</dd>
            </div>
          </dl>
          <p className="mt-4 font-mono text-sm text-muted">
            Cutoff {cutoff.toFixed(1)}
            {chosen === null && ", the one the detector uses"}
          </p>
          <div className="mt-4 flex flex-wrap gap-3">
            <button type="button" className="btn text-sm" onClick={() => setChosen(null)} disabled={chosen === null}>
              Detector&apos;s cutoff
            </button>
            <button type="button" className="btn text-sm" onClick={balance} disabled={!data}>
              Equal errors
            </button>
          </div>
        </div>

        {data && (
          <table className="w-full table-fixed self-start text-center">
            <caption className="mb-3 text-left text-muted">What happens to every clip</caption>
            <thead className="text-sm text-muted">
              <tr>
                <td />
                <th scope="col" className="pb-2 font-medium">Said real</th>
                <th scope="col" className="pb-2 font-medium">Said fake</th>
              </tr>
            </thead>
            <tbody className="font-mono">
              <Row name="Real" total={data.realClips} saidFake={alarms} wrong="fake" />
              <Row name="Fake" total={data.fakeClips} saidFake={1 - missed} wrong="real" />
            </tbody>
          </table>
        )}
      </div>

      <p className="mt-8 border-t border-line pt-5 text-sm text-muted">
        These are real saved scores, thinned out to keep the page light, so rates can differ from the
        table above by a few tenths of a point. This is for exploring only: the detector&apos;s cutoff was
        chosen on separate validation clips, because choosing it here would be marking its own homework.
      </p>
    </div>
  );
}

function Row({ name, total, saidFake, wrong }: { name: string; total: number; saidFake: number; wrong: "real" | "fake" }) {
  const fake = Math.round(total * saidFake);
  const cell = (n: number, isWrong: boolean) => (
    <td className="p-1">
      <span className={`block rounded-lg border bg-raised py-4 text-lg ${isWrong ? "border-fake" : "border-line"}`}>
        {count(n)}
        <span className="block font-sans text-xs text-muted">{isWrong ? "wrong" : "right"}</span>
      </span>
    </td>
  );
  return (
    <tr>
      <th scope="row" className="pr-2 text-left font-sans text-sm font-medium text-muted">{name}</th>
      {cell(total - fake, wrong === "real")}
      {cell(fake, wrong === "fake")}
    </tr>
  );
}
