import Link from "next/link";
import { lab } from "@/lib/lab";
import { find, outOf100, percent } from "@/lib/results";
import { attack, indian as indianRow, outside } from "@/lib/weakspots";
import { Reveal } from "./motion";

const eer = (id: string, v: "v1" | "v2") => percent(find(id)[v]?.eer ?? 0);

const attacked = (v: "v2" | "v3", method: string, direction: string, after: string, snr: number) =>
  lab.versions[v]!.attack.rows.find(
    (r) => r.method === method && r.direction === direction && r.after === after && r.snr === snr,
  )?.fooled ?? 0;
const DIRECTIONS = ["fakeToReal", "realToFake"];
const between = (shares: number[]) => `${outOf100(Math.min(...shares))} to ${outOf100(Math.max(...shares))}`;
const compressed = (v: "v2" | "v3") =>
  DIRECTIONS.flatMap((d) => ["mp3", "opus"].map((after) => attacked(v, "eot", d, after, 40)));
const plain = (v: "v2" | "v3", snr: number) => DIRECTIONS.map((d) => attacked(v, "pgd", d, "none", snr));
const hindi = (v: "v2" | "v3") =>
  percent(lab.versions[v]!.sources?.find((s) => s.source === "fleurs" && s.tool === "all")?.eer ?? 0);
const openslr = (v: "v2" | "v3") =>
  percent(lab.versions[v]!.sources?.find((s) => s.source === "openslr" && s.tool === "all")?.eer ?? 0);

/** The honest summary. Every number comes from the results files. */
export function Findings() {
  const indian = lab.versions.v2!.indian.groups.all;
  const mp3 = attack("v2", false, "fakeToReal", "mp3");
  const mlaad = outside("mlaad_tiny_en", "tools no version trained on", "v2");
  const [vc, tts] = [indianRow("Fakes by voice conversion", "v2"), indianRow("Fakes by text-to-speech", "v2")];
  const [vcNew, ttsNew] = [indianRow("Fakes by voice conversion", "v3_1"), indianRow("Fakes by text-to-speech", "v3_1")];
  const [lecturers, lecturersNew] = [outside("indian_lectures", "all", "v2"), outside("indian_lectures", "all", "v3_1")];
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
      text: `On my Indian voices, version 2 calls ${outOf100(indian.falseAlarms)} of 100 real people fake. The recordings cause it, not the languages: other recordings in the same languages mostly pass.`,
    },
    {
      title: "Adding a source fixes that source, not the problem",
      text: `Version 3 trained on some of those recordings, and its error there fell from ${openslr("v2")} to ${openslr("v3")}. On Hindi clips from a collection it never saw, it went from ${hindi("v2")} to ${hindi("v3")}: no better.`,
    },
    {
      title: "It can be fooled on purpose",
      text: `Someone with the model file can flip ${between(plain("v2", 60))} of 100 correct verdicts of version 2 with a change that has a millionth of the voice’s energy. Practising on attacks brought that to ${between(plain("v3", 60))} for version 3. With a louder change (40 dB), at least ${outOf100(Math.min(...plain("v3", 40)))} of 100 still flip.`,
    },
    {
      title: "Compression is not a shield",
      text: mp3
        ? `An attack made for MP3 and Opus still flips ${outOf100(mp3.mean)} of 100 correct verdicts of version 2 after MP3, averaged over four loudness levels, on 500 fakes. It helps, but it is no defence.`
        : `An attack made for MP3 and Opus still flips ${between(compressed("v2"))} of 100 verdicts after them, and ${between(compressed("v3"))} for version 3. That was a small test, about 30 clips of each kind.`,
    },
    ...(mlaad && tts && lecturers
      ? [
          {
            title: "On someone else's test set, it is guessing",
            text: `On MLAAD, 64 text-to-speech tools that no version trained on, version 2's error rate is ${percent(mlaad.eer!)} (50% is a coin flip). Scores on my own tests don't carry over to a new source.`,
          },
          {
            title: "Text-to-speech is harder than voice conversion",
            text: `On Indian voices, version 2 has ${percent(vc!.eer!)} error on converted voices and ${percent(tts.eer!)} on text-to-speech. Version 3.1 cut the first to ${percent(vcNew!.eer!)} but the second only to ${percent(ttsNew!.eer!)}.`,
          },
          {
            title: "A stricter cutoff moves the mistakes",
            text: `Version 3.1 misses far fewer fakes, but its cutoff calls ${outOf100(lecturersNew!.falseAlarms!)} of 100 real Indian lecturers fake, against ${outOf100(lecturers.falseAlarms!)} for version 2. That is one reason version 2 stays live.`,
          },
        ]
      : []),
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
        <Link href="/research" prefetch={false} className="link">Read the full story</Link>
      </p>
    </>
  );
}
