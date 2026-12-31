import { isTraining, outOf100, percent, results, VERSIONS } from "@/lib/results";
import { RateBar } from "./rate-bar";

const TOOLS = [
  { key: "chatterbox", title: "Chatterbox", about: "Never used in training, so this is the fairest check." },
  { key: "f5", title: "F5-TTS", about: "Versions 2 and 3 trained on other clones made with it." },
  { key: "qwen3", title: "Qwen3-TTS", about: "Versions 2 and 3 trained on other clones made with it. Still the hardest." },
];
const mine = results.tests.find((t) => t.id === "my_fakes");
const find = (id: string) => [...results.tests, ...results.robustness].find((t) => t.id === id);

/** Error rate for each voice-cloning tool, against the same real clips. */
export function CloningTools({ stacked = false }: { stacked?: boolean }) {
  return (
    <div className={`grid gap-5 ${stacked ? "" : "lg:grid-cols-3"}`}>
      {TOOLS.map(({ key, title, about }) => {
        const newest = mine?.v2?.tools?.[key];
        return (
          <article key={key} className="card flex flex-col p-6">
            <h4 className="font-display text-xl font-semibold">{title}</h4>
            <p className="mt-2 mb-6 text-muted">{about}</p>
            <div className="mt-auto space-y-3">
              {VERSIONS.map((v) => {
                const found = mine?.[v]?.tools?.[key];
                return (
                  <RateBar
                    key={v}
                    version={v}
                    value={found?.eer ?? null}
                    max={0.6}
                    training={isTraining(v)}
                    range={found?.eerLow != null && found.eerHigh != null ? [found.eerLow, found.eerHigh] : null}
                  />
                );
              })}
            </div>
            {newest && (
              <p className="mt-4 text-sm text-muted">
                At its real cutoff, version 2 misses {percent(newest.missedFakes)} of these clones.
              </p>
            )}
          </article>
        );
      })}
    </div>
  );
}

/** What to keep in mind when reading version 2's numbers. */
export function Caveats() {
  const change = (id: string) => {
    const test = find(id);
    return test?.v1 && test.v2 ? `${percent(test.v1.eer)} to ${percent(test.v2.eer)}` : "not tested";
  };
  const missed = results.tests.flatMap((t) => (t.v2 ? [t.v2.missedFakes] : []));
  const hardest = find("noise_0db")?.v2;
  return (
    <ul className="list-disc space-y-3 pl-6 marker:text-accent">
      <li>
        <strong>In-the-Wild is no longer new to version 2.</strong> It trained on other speakers from the same
        collection. The test speakers were held out, but they come from the same source, so expect worse
        results on audio from somewhere else.
      </li>
      <li>
        <strong>Few speakers.</strong> The In-the-Wild test has only 16, and my own set has 24, all made the same way as
        the clones in training.
      </li>
      <li>
        <strong>Clean phone sound got slightly worse,</strong> by about one point: {change("resample_8k")} for plain 8 kHz
        sound and {change("g711_alaw_8k")} for a landline call.
      </li>
      <li>
        <strong>Very loud noise is still hard.</strong> With noise as loud as the voice the error rate is{" "}
        {percent(hardest?.eer ?? 0)}, and version 2 answers “unsure” for {outOf100(hardest?.unsure ?? 0)} of 100 clips.
      </li>
      <li>
        <strong>It misses more fakes than I aimed for.</strong> The cutoff was set to miss at most 2% on validation
        clips. On the test sets it misses {Math.round(Math.min(...missed) * 100)} to{" "}
        {Math.round(Math.max(...missed) * 100)}%. I left it there, because adjusting it now would be tuning on test
        data.
      </li>
    </ul>
  );
}
