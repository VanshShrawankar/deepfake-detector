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
type Lab = {
  groups: Record<string, string>;
  versions: Record<
    LabVersion,
    {
      indian: { groups: Record<string, IndianResult>; conditions: Record<string, IndianResult> };
      /** The same languages from another collection, to tell a language from a recording style. */
      recordings?: RecordingCheck[];
      attack: { steps: Record<string, number>; rows: AttackResult[] };
    } | null
  >;
};

/** Written by scripts/build_lab_data.py. */
export const lab = data as unknown as Lab;
export const LAB_VERSIONS = (["v2", "v3"] as const).filter((v) => lab.versions[v]);
export const v3Done = lab.versions.v3 !== null;
/** The newest version with lab results. */
export const LAB_NEWEST: LabVersion = v3Done ? "v3" : "v2";
