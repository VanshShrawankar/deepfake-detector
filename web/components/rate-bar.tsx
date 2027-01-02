"use client";

import { m } from "framer-motion";
import { percent, type VersionId } from "@/lib/results";

const FILL = { v1: "bg-v1", v2: "bg-accent", v3: "bg-v3", v3_1: "bg-v31" };
const LABEL = { v1: "v1", v2: "v2", v3: "v3", v3_1: "v3.1" };

/** One version's rate as a labelled bar. `max` is the rate that fills the whole width. */
export function RateBar({
  version,
  value,
  max,
  range,
  training = false,
}: {
  version: VersionId | "v3" | "v3_1";
  value: number | null;
  max: number;
  range?: [number, number] | null;
  training?: boolean;
}) {
  const at = (share: number) => `${Math.min(100, (share / max) * 100)}%`;
  return (
    <div className="group/bar relative grid grid-cols-[2.25rem_1fr_4.5rem] items-center gap-3">
      {value !== null && (
        <span className="tip" aria-hidden="true">
          Version {LABEL[version].slice(1)}: {percent(value, 2)}
          {range && <span className="block text-muted">95% range {percent(range[0])} to {percent(range[1])}</span>}
        </span>
      )}
      <span className="font-mono text-sm text-muted">{LABEL[version]}</span>
      <div className={`relative h-3 rounded-r-sm ${value === null ? "border border-dashed border-edge" : "bg-raised"}`}>
        {value !== null && (
          <m.span
            className={`absolute inset-y-0 left-0 min-w-0.5 rounded-r-sm ${FILL[version]}`}
            initial={{ width: "0%" }}
            whileInView={{ width: at(value) }}
            animate={{ width: at(value) }}
            viewport={{ once: true }}
            transition={{ duration: 0.6 }}
          />
        )}
        {range && (
          <span
            className="absolute top-1/2 h-px -translate-y-1/2 bg-ink"
            style={{ left: at(range[0]), width: `calc(${at(range[1])} - ${at(range[0])})` }}
          />
        )}
      </div>
      <span className={`text-right font-mono text-sm ${value === null ? "text-muted" : ""}`}>
        {value !== null ? percent(value) : training ? "training" : "not tested"}
      </span>
    </div>
  );
}
