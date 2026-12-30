/** The decision rule, as in models/calibration.py. */

export type Leaning = "REAL" | "FAKE";
export type Verdict = Leaning | "UNSURE";
export type Calibration = { threshold: number; unsure_low: number; unsure_high: number };
export type Judged = { score: number; verdict: Verdict; leaning: Leaning; fakeScore: number };

export function judge(score: number, { threshold, unsure_low, unsure_high }: Calibration): Judged {
  const leaning = score > threshold ? "REAL" : "FAKE";
  const unsure = score > unsure_low && score <= unsure_high;
  const distance = Math.min(50, Math.max(-50, score - threshold));
  return {
    score,
    leaning,
    verdict: unsure ? "UNSURE" : leaning,
    fakeScore: 1 / (1 + Math.exp(distance)), // 0.5 at the cutoff; not a true probability
  };
}

export const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;
