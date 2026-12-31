import { find, LIVE } from "@/lib/results";
import { CountUp } from "./count-up";

/** Three numbers from results.json, for the version that runs on this site. */
export function HeadlineNumbers() {
  const wild = find("in_the_wild")[LIVE]?.eer;
  const unseenTool = find("my_fakes")[LIVE]?.tools?.chatterbox?.eer;
  const facts = [
    wild != null && {
      value: wild * 100, digits: 1,
      title: "error rate on internet clips",
      about: "Real and fake clips of 16 public figures the detector had never heard.",
    },
    unseenTool != null && {
      value: unseenTool * 100, digits: 1,
      title: "error rate on an unseen cloning tool",
      about: "Chatterbox, a 2025 tool that was kept out of training on purpose.",
    },
    { value: 100, digits: 0, title: "on your device", about: "The model runs inside your browser. Your audio is never uploaded." },
  ].filter((fact) => !!fact);
  return (
    <div>
      <dl className="grid gap-px overflow-hidden rounded-card border border-line bg-line md:grid-cols-3">
        {facts.map(({ value, digits, title, about }) => (
          <div key={title} className="flex flex-col bg-surface p-6 lg:p-8">
            <dt className="order-2 mt-3 font-semibold">{title}</dt>
            <dd className="order-1 font-display text-title font-bold text-accent tabular-nums">
              <CountUp value={value} digits={digits} suffix="%" />
            </dd>
            <dd className="order-3 mt-1 text-sm text-muted">{about}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-4 text-sm text-muted">
        Equal error rate: lower is better, 50% is guessing. It does worse elsewhere:{" "}
        <a href="#findings" className="link">what I found</a>.
      </p>
    </div>
  );
}
