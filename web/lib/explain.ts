import type { Prediction } from "./detector";

export function confidenceLabel(confidence: number): string {
  return confidence > 0.99 ? "over 99%" : `${Math.round(confidence * 100)}%`;
}

/** Said loudly when the average leans real but a part doesn't: the average can hide a fake part. */
export function warning({ leaning, parts }: Prediction): string | null {
  const fakes = parts.filter((part) => part.leaning === "FAKE").length;
  if (leaning === "FAKE" || fakes === 0) return null;
  return `Be careful: ${fakes} of the ${parts.length} pieces ${fakes === 1 ? "sounds" : "sound"} fake, even though the average leans real. Part of this clip may be computer-made. See the timeline below.`;
}

/** What the result means, in everyday words. */
export function explain(result: Prediction): string[] {
  const { verdict, leaning, confidence, parts } = result;
  const fake = leaning === "FAKE";
  const unsure = verdict === "UNSURE";
  const fakes = parts.filter((part) => part.leaning === "FAKE").length;
  const warned = warning(result) !== null;
  const lines: string[] = [];
  if (unsure) {
    lines.push(
      `This one is too close to call. It leans ${fake ? "fake" : "real"}, but not clearly enough for a verdict. A longer or cleaner recording may help.`,
    );
  } else if (confidence < 0.65) {
    lines.push(`This was a close call, so treat it as a weak ${fake ? "fake" : "real"}.`);
  } else if (fake) {
    lines.push(
      `This voice has ${confidence < 0.9 ? "some" : "strong"} traces the model links to computer-made speech.`,
    );
  } else if (!warned) {
    lines.push(
      `The model found ${confidence < 0.9 ? "few" : "almost no"} traces of computer-made speech in this voice.`,
    );
  }
  if (parts.length > 1 && !warned) {
    lines.push(
      `Your clip was checked in ${parts.length} pieces and the scores were averaged. ${
        fakes === 0 ? "None" : fakes === parts.length ? "All" : fakes
      } of them ${fakes === 1 ? "leans" : "lean"} fake.`,
    );
  }
  lines.push(
    fake || unsure || warned
      ? "If this was a call about money or codes, hang up and ring back on a number you already trust."
      : "A real verdict isn't a guarantee. New voice-cloning tools can get past detectors.",
  );
  return lines;
}
