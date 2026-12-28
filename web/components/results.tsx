import data from "@/data/results.json";

type Value = number | null;
type Results = {
  model: string;
  eer: { asvspoof: Value; inTheWild: Value };
  robustness: { condition: string; eer: Value }[];
  comparison: {
    clips: Value;
    rows: { name: string; ours?: boolean; accuracy: Value; missedFakes: Value; falseAlarms: Value }[];
  };
};

const results = data as Results;
const percent = (value: Value) => (value === null ? "Pending" : `${value.toFixed(1)}%`);
const tone = (value: Value) => (value === null ? "text-muted" : "");

export function ResultsSection() {
  const { eer, robustness, comparison, model } = results;
  const measured = [
    eer.asvspoof,
    eer.inTheWild,
    ...robustness.map((r) => r.eer),
    ...comparison.rows.flatMap((r) => [r.accuracy, r.missedFakes, r.falseAlarms]),
  ];
  const worst = Math.max(10, ...robustness.map((r) => r.eer ?? 0));

  return (
    <div className="space-y-12">
      <p className="max-w-prose text-muted">
        Error rate here means equal error rate (EER): the point where the model misses as many fakes
        as it wrongly flags real voices. Lower is better, and 50% is guessing. Model: {model}.
        {measured.includes(null) && " Numbers marked “Pending” haven't been measured yet."}
      </p>

      <div className="grid gap-5 sm:grid-cols-2">
        <Stat title="ASVspoof 2019" value={eer.asvspoof}
          note="Error rate on the benchmark the model was trained for, with mostly new kinds of fakes." />
        <Stat title="In-the-Wild" value={eer.inTheWild}
          note="Error rate on clips of public figures from the internet, unlike anything in training. The harder test." />
      </div>

      <div className="grid gap-12 lg:grid-cols-2">
        <table className="w-full self-start text-left">
          <caption className="pb-4 text-left font-display text-xl font-semibold">
            Does it survive a phone call?
          </caption>
          <thead className="text-sm text-muted">
            <tr className="border-b border-line">
              <th scope="col" className="py-2 font-medium">Audio quality</th>
              <th scope="col" className="py-2 text-right font-medium">Error rate</th>
            </tr>
          </thead>
          <tbody>
            {robustness.map((row) => (
              <tr key={row.condition} className="border-b border-line">
                <th scope="row" className="py-3 pr-4 font-normal">
                  {row.condition}
                  {row.eer !== null && (
                    <span
                      aria-hidden="true"
                      className="mt-2 block h-2 min-w-0.5 rounded-r bg-muted"
                      style={{ width: `${(row.eer / worst) * 100}%` }}
                    />
                  )}
                </th>
                <td className={`py-3 text-right align-top tabular-nums ${tone(row.eer)}`}>
                  {percent(row.eer)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        <div className="self-start">
          <table className="w-full text-left">
            <caption className="pb-4 text-left font-display text-xl font-semibold">
              Against online detectors
            </caption>
            <thead className="text-sm text-muted">
              <tr className="border-b border-line">
                <th scope="col" className="py-2 align-bottom font-medium">Detector</th>
                <th scope="col" className="py-2 pl-3 text-right align-bottom font-medium">Correct</th>
                <th scope="col" className="py-2 pl-3 text-right align-bottom font-medium">Fakes missed</th>
                <th scope="col" className="py-2 pl-3 text-right align-bottom font-medium">Real flagged</th>
              </tr>
            </thead>
            <tbody>
              {comparison.rows.map((row) => (
                <tr key={row.name} className="border-b border-line">
                  <th scope="row" className={`py-3 pr-4 ${row.ours ? "font-semibold" : "font-normal"}`}>
                    {row.name}
                  </th>
                  {[row.accuracy, row.missedFakes, row.falseAlarms].map((value, i) => (
                    <td key={i} className={`py-3 pl-3 text-right tabular-nums ${tone(value)}`}>
                      {percent(value)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-sm text-muted">
            {comparison.clips === null
              ? "Every detector will be given the same clips."
              : `Every detector was given the same ${comparison.clips} clips.`}
          </p>
        </div>
      </div>
    </div>
  );
}

function Stat({ title, value, note }: { title: string; value: Value; note: string }) {
  return (
    <div className="rounded-2xl border border-line bg-surface p-6">
      <h3 className="font-semibold">{title}</h3>
      <p className={`mt-2 font-display font-bold ${value === null ? "text-3xl text-muted" : "text-5xl"}`}>{percent(value)}</p>
      <p className="mt-3 text-muted">{note}</p>
    </div>
  );
}
