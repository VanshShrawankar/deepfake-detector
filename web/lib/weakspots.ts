import data from "@/data/weakspots.json";

export type WeakVersion = "v2" | "v3" | "v3_1";
export type Numbers = {
  speakers: number;
  real: number;
  fake: number;
  unsure: number;
  eer?: number;
  eerLow?: number | null;
  eerHigh?: number | null;
  missedFakes?: number;
  missedFakesLow?: number;
  missedFakesHigh?: number;
  falseAlarms?: number;
  falseAlarmsLow?: number;
  falseAlarmsHigh?: number;
};
export type OutsideRow = Numbers & { benchmark: string; title: string; part: string; version: WeakVersion };
export type IndianRow = Numbers & { group: string; title: string; version: WeakVersion; trainedOnIt?: boolean | null };
export type AttackRow = {
  version: WeakVersion;
  defended: boolean;
  direction: "fakeToReal" | "realToFake";
  after: string;
  clips: number;
  mean: number;
  unsure: number;
  levels: Record<string, number>;
};
type Side = { real: number; fake: number; eer: number; missedFakes: number; falseAlarms: number; unsure: number };
export type DefenceRow = { version: WeakVersion; test: string; passes: number; plain: Side; defended: Side };

export type GateCheck = { check: string; name: string; old: number | null; new: number | null; passed: boolean; note: string };
export type ComparisonRow = {
  test: string;
  version: "v2" | "v3_1";
  real: number;
  fake: number;
  eer: number;
  eerLow: number | null;
  eerHigh: number | null;
  missedFakes: number;
  falseAlarms: number;
  unsure: number;
  change: number | null;
  changeLow: number | null;
  changeHigh: number | null;
};

type WeakSpots = {
  gate?: { passed: boolean; checks: GateCheck[] };
  comparison?: ComparisonRow[];
  cutoffs: Record<string, number>;
  outside: OutsideRow[];
  indian: IndianRow[];
  attacks: AttackRow[];
  defence: DefenceRow[];
};

export const weak = data as unknown as WeakSpots;
export const WEAK_VERSIONS: WeakVersion[] = ["v2", "v3", "v3_1"];
export const LABEL: Record<WeakVersion, string> = { v2: "v2", v3: "v3", v3_1: "v3.1" };
export const hasWeakSpots = weak.indian.length > 0;

export const outside = (benchmark: string, part: string, version: WeakVersion) =>
  weak.outside.find((r) => r.benchmark === benchmark && r.part === part && r.version === version);
export const indian = (group: string, version: WeakVersion) =>
  weak.indian.find((r) => r.group === group && r.version === version);
export const attack = (version: WeakVersion, defended: boolean, direction: AttackRow["direction"], after: string) =>
  weak.attacks.find((r) => r.version === version && r.defended === defended && r.direction === direction && r.after === after);
export const compared = (test: string, version: "v2" | "v3_1") =>
  weak.comparison?.find((r) => r.test === test && r.version === version);
