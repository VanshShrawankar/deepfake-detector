import type { Scores } from "./results";

/** Scores outside this range are drawn at its edges. */
export const LOW = -32;
export const HIGH = 32;

let scores: Promise<Scores> | null = null;

/** The saved scores of the test clips (150 kB), fetched once and only when something needs them. */
export function loadScores(): Promise<Scores> {
  scores ??= fetch("/data/scores.json").then((r) => {
    if (!r.ok) throw new Error(String(r.status));
    return r.json() as Promise<Scores>;
  });
  scores.catch(() => (scores = null)); // so that the next try starts afresh
  return scores;
}

export const share = (values: number[], test: (v: number) => boolean) =>
  values.filter(test).length / values.length;

/** Both kinds of mistakes at a cutoff: a score above it is called real. */
export const mistakes = (clips: { real: number[]; fake: number[] }, cutoff: number) => ({
  missed: share(clips.fake, (s) => s > cutoff),
  alarms: share(clips.real, (s) => s <= cutoff),
});
