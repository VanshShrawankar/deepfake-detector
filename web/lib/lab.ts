import data from "@/data/lab.json";

export type LabVersion = "v2" | "v3";
export type IndianResult = {
  real: number;
  fake: number;
  speakers: number;
  eer: number;
  eerLow: number | null;
  eerHigh: number | null;
  auc: number;
  missedFakes: number;
  falseAlarms: number;
  unsure: number;
};
export type RecordingCheck = {
  language: string;
  source: "FLEURS" | "OpenSLR";
  processing: "as recorded" | "processed";
  clips: number;
  false_alarm_rate: number;
  low: number;
  high: number;
};
export type Direction = "fakeToReal" | "realToFake";
export type AttackResult = {
  method: "no attack" | "pgd" | "eot";
  direction: Direction;
  /** Loudest allowed change: how many dB quieter than the voice. */
  snr: number | null;
  after: "none" | "mp3" | "opus";
  clips: number;
  fooled: number;
  low: number;
  high: number;
  unsure: number;
};
export type SourceResult = {
  source: "openslr" | "arctic" | "fleurs";
  title: string;
  /** Version 3 trained on other speakers from the same collection. */
  trainedByV3: boolean;
  tool: "all" | "chatterbox";
  real: number;
  fake: number;
  eer: number;
  missedFakes: number;
  falseAlarms: number;
};
/** One line of the release rule, with rates from 0 to 1. */
export type Check = { check: string; old: number; new: number; passed: boolean };
type Lab = {
  gate: { passed: boolean; checks: Check[] } | null;
  groups: Record<string, string>;
  versions: Record<
    LabVersion,
    {
      indian: { groups: Record<string, IndianResult>; conditions: Record<string, IndianResult> };
      /** The same languages from another collection, to tell a language from a recording style. */
      recordings?: RecordingCheck[];
      /** The same clips, split by the collection they come from. */
      sources?: SourceResult[];
      attack: { steps: Record<string, number>; rows: AttackResult[] };
    } | null
  >;
};

/** Written by scripts/build_lab_data.py. */
export const lab = data as unknown as Lab;
export const LAB_VERSIONS = (["v2", "v3"] as const).filter((v) => lab.versions[v]);
