import data from "@/data/results.json";
import type { Calibration } from "./verdict";

export type VersionId = "v1" | "v2";
export type Version =
  | { status: "training"; name: string }
  | { status: "done"; name: string; cutoff: number; unsureLow: number; unsureHigh: number };
/** Rates are shares from 0 to 1. */
export type Measured = {
  real: number;
  fake: number;
  eer: number;
  eerLow: number | null;
  eerHigh: number | null;
  auc: number;
  missedFakes: number;
  falseAlarms: number;
  unsure: number | null;
  /** Share of fakes caught, for each voice-cloning model. */
  caught?: Record<string, number>;
  /** Each voice-cloning model's clones against all real clips of the test. */
  tools?: Record<
    string,
    { clips: number; eer: number; eerLow: number | null; eerHigh: number | null; missedFakes: number; unsure: number }
  >;
  /** 95% range of the change in EER since version 1. */
  eerChange?: [number, number];
};
export type Test = {
  id: string;
  title: string;
  about: string;
  v1: Measured | null;
  v2: Measured | null;
};
export type Results = {
  versions: Record<VersionId, Version>;
  tests: Test[];
  robustness: Test[];
};

/** Written by scripts/build_site_data.py. */
export const results = data as unknown as Results;
export const VERSIONS: VersionId[] = ["v1", "v2"];
export const v2Done = results.versions.v2.status === "done";

export const percent = (share: number, digits = 1) => `${(share * 100).toFixed(digits)}%`;
/** "about 61 of 100", without rounding a small rate to none or a large one to all. */
export function outOf100(share: number): string {
  if (share > 0 && share < 0.01) return "fewer than 1";
  if (share > 0.99 && share < 1) return "more than 99";
  return String(Math.round(share * 100));
}
export const count = (n: number) => n.toLocaleString("en-US");

export function find(id: string): Test {
  const test = [...results.tests, ...results.robustness].find((t) => t.id === id);
  if (!test) throw new Error(`results.json has no test called ${id}`);
  return test;
}

export type Scores = Record<
  string,
  Partial<Record<VersionId, { real: number[]; fake: number[]; realClips: number; fakeClips: number }>>
>;

export function calibrationOf(version: Version): Calibration | null {
  return version.status === "done"
    ? { threshold: version.cutoff, unsure_low: version.unsureLow, unsure_high: version.unsureHigh }
    : null;
}
