import Link from "next/link";
import { LAB_NEWEST, lab } from "@/lib/lab";
import { find, nameOf, outOf100, percent, results } from "@/lib/results";
import { Reveal } from "./motion";

const eer = (id: string, v: "v1" | "v2") => percent(find(id)[v]?.eer ?? 0);

/** The honest summary. Every number comes from the results files. */
export function Findings() {
  const tested = lab.versions[LAB_NEWEST]!;
  const indian = tested.indian.groups.all;
  const attack = (method: string, direction: string, after: string) =>
    tested.attack.rows.find((r) => r.method === method && r.direction === direction && r.after === after && r.snr === 40)?.fooled ?? 0;
  const flips = Math.min(attack("pgd", "fakeToReal", "none"), attack("pgd", "realToFake", "none"));
  const later = ["fakeToReal", "realToFake"].flatMap((d) => ["mp3", "opus"].map((after) => attack("eot", d, after)));
  const who = nameOf(LAB_NEWEST);
  const findings = [
    {
      title: "A good benchmark score says little",
      text: `Version 1 had ${eer("asvspoof", "v1")} error on the standard benchmark, and ${eer("my_fakes", "v1")} on voices I cloned with current tools. That is guessing.`,
    },
    {
      title: "Training on its failures fixed most of them",
      text: `Version 2 practised on damaged audio, internet clips and modern clones. The error fell from ${eer("in_the_wild", "v1")} to ${eer("in_the_wild", "v2")} on internet clips and from ${eer("my_fakes", "v1")} to ${eer("my_fakes", "v2")} on my clones.`,
    },
    {
      title: "A new source of recordings still breaks it",
      text: `On my Indian voices, ${who} calls ${outOf100(indian.falseAlarms)} of 100 real people fake. The recordings cause it, not the languages: other recordings in the same languages mostly pass.`,
    },
    {
      title: "It can be fooled on purpose",
      text: `Someone with the model file can flip ${outOf100(flips)} of 100 correct verdicts with a change that has 1/10,000 of the voice’s energy.`,
    },
    {
      title: "Compression is not a shield",
      text: `An attack made for MP3 and Opus still flips ${outOf100(Math.min(...later))} to ${outOf100(Math.max(...later))} of 100 verdicts after them. That was a small test, about 25 clips of each kind.`,
    },
  ];
  return (
    <>
      <ol className="divide-y divide-line border-y border-line">
        {findings.map(({ title, text }) => (
          <li key={title}>
            <Reveal className="grid gap-x-12 gap-y-3 py-7 md:grid-cols-[1fr_1.35fr] md:py-9">
              <h3 className="text-heading font-semibold">{title}</h3>
              <p className="max-w-prose text-lead text-muted">{text}</p>
            </Reveal>
          </li>
        ))}
      </ol>
      <p className="mt-8 text-lead">
        {results.versions.v3.status === "training" && "Version 3 is training now to fix the third and fourth. "}
        <Link href="/research" prefetch={false} className="link">Read the full story</Link>
      </p>
    </>
  );
}
