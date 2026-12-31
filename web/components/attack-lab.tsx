"use client";

import { m } from "framer-motion";
import { useState } from "react";
import { type Direction, LAB_VERSIONS, lab, type LabVersion } from "@/lib/lab";
import { percent } from "@/lib/results";

const rowsOf = (v: LabVersion) => lab.versions[v]!.attack.rows;
const levels = [...new Set(rowsOf("v2").flatMap((r) => (r.snr === null ? [] : [r.snr])))].sort((a, b) => b - a);
const hasEot = rowsOf("v2").some((r) => r.method === "eot");
const VIEWS = [
  { id: "none", title: "Straight from the attacker", method: "pgd", after: "none" },
  { id: "mp3", title: "After MP3", method: "pgd", after: "mp3" },
  { id: "opus", title: "After a voice note (Opus)", method: "pgd", after: "opus" },
  { id: "eot-mp3", title: "Attack made for MP3 and Opus, after MP3", method: "eot", after: "mp3" },
  { id: "eot-opus", title: "Same attack, after Opus", method: "eot", after: "opus" },
].filter((view) => view.method !== "eot" || hasEot);
/** The energy of the change, as a share of the voice's energy. */
const energy = (snr: number) => `1/${Math.round(10 ** (snr / 10)).toLocaleString("en")}`;
const untouched = (direction: Direction, after: string) =>
  rowsOf("v2").find((r) => r.snr === null && r.direction === direction && r.after === after)?.fooled ?? 0;
const DIRECTIONS: { id: Direction; title: string; about: string }[] = [
  { id: "fakeToReal", title: "Making a fake pass as real", about: "What a scammer wants." },
  { id: "realToFake", title: "Making a real voice look fake", about: "What someone wants who needs to discredit a real recording." },
];
/** The louder EOT attacks were tested on fewer clips, so this can be a range. */
const clipsUsed = (method: string, direction: Direction) => {
  const counts = rowsOf("v2").filter((r) => r.method === method && r.direction === direction).map((r) => r.clips);
  const [least, most] = [Math.min(...counts), Math.max(...counts)];
  return least === most ? `${most}` : `${least} to ${most}`;
};
const FILL = { v2: "bg-accent", v3: "bg-v3" };

/** How often a deliberate attack flips the verdict, by how loud the change may be. */
export function AttackLab() {
  const [id, setId] = useState("none");
  const view = VIEWS.find((v) => v.id === id)!;
  const find = (v: LabVersion, direction: Direction, snr: number) =>
    rowsOf(v).find(
      (r) => r.method === view.method && r.after === view.after && r.direction === direction && r.snr === snr,
    );

  return (
    <div className="card p-6 md:p-8">
      <fieldset className="flex flex-wrap gap-2">
        <legend className="mb-3 text-muted">How the attacked clip reaches the detector</legend>
        {VIEWS.map((v) => (
          <label
            key={v.id}
            className="rounded-lg border border-line px-4 py-2.5 text-sm text-muted transition-colors hover:text-ink has-checked:border-accent has-checked:text-ink has-focus-visible:outline-2 has-focus-visible:outline-accent"
          >
            <input
              type="radio"
              name="attack-view"
              className="sr-only"
              checked={v.id === id}
              onChange={() => setId(v.id)}
            />
            {v.title}
          </label>
        ))}
      </fieldset>
      <div className="mt-10 grid gap-12 lg:grid-cols-2">
        {DIRECTIONS.map(({ id: direction, title, about }) => (
          <figure key={direction}>
            <figcaption>
              <h3 className="text-xl font-semibold">{title}</h3>
              <p className="mt-1 text-muted">{about}</p>
            </figcaption>
            <ul className="mt-6 grid grid-cols-4 gap-3" aria-label={`Verdicts flipped: ${title}`}>
              {levels.map((snr) => (
                <li key={snr} className="text-center">
                  <div className="flex h-48 items-end justify-center gap-1 border-b border-line">
                    {LAB_VERSIONS.map((v) => {
                      const found = find(v, direction, snr);
                      return (
                        <div key={v} className="flex h-full w-10 flex-col justify-end">
                          <span className="mb-1 font-mono text-xs">
                            {LAB_VERSIONS.length > 1 && <span className="sr-only">{v}: </span>}
                            {found ? percent(found.fooled, 0) : "n/a"}
                          </span>
                          <m.span
                            title={found && `95% range: ${percent(found.low, 0)} to ${percent(found.high, 0)}; unsure: ${percent(found.unsure, 0)}`}
                            className={`min-h-0.5 rounded-t-sm ${FILL[v]}`}
                            initial={{ height: "0%" }}
                            whileInView={{ height: `${(found?.fooled ?? 0) * 85}%` }}
                            animate={{ height: `${(found?.fooled ?? 0) * 85}%` }}
                            viewport={{ once: true }}
                            transition={{ duration: 0.6 }}
                          />
                        </div>
                      );
                    })}
                  </div>
                  <span className="mt-2 block font-mono text-sm">{snr} dB</span>
                  <span className="block text-xs text-muted">{energy(snr)}</span>
                </li>
              ))}
            </ul>
          </figure>
        ))}
      </div>
      <p className="mt-8 text-sm text-muted">
        Share of clips whose correct verdict became the opposite one, out of {clipsUsed(view.method, "fakeToReal")} fakes and{" "}
        {clipsUsed(view.method, "realToFake")} real clips. The number of dB says how much quieter the added change is than the
        voice, and the fraction is its share of the voice&apos;s energy, so further right is louder.
        {view.after !== "none" && ` ${view.after === "mp3" ? "MP3" : "Opus"} alone, without any attack, flips ${percent(untouched("fakeToReal", view.after), 0)} of the fakes and ${percent(untouched("realToFake", view.after), 0)} of the real clips for version 2.`}
        {LAB_VERSIONS.length > 1 && " Teal is version 2, violet is version 3."}
      </p>
    </div>
  );
}
