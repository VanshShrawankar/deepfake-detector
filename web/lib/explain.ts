import type { Prediction } from "./detector";

export function confidenceLabel(confidence: number): string {
  return confidence > 0.99 ? "over 99%" : `${Math.round(confidence * 100)}%`;
}

/** What the result means, in everyday words. */
export function explain({ verdict, leaning, confidence, parts }: Prediction): string[] {
  const fake = leaning === "FAKE";
  const unsure = verdict === "UNSURE";
  const fakes = parts.filter((part) => part.leaning === "FAKE").length;
  const mixed = fakes > 0 && fakes < parts.length;
  const lines: string[] = [];
  if (mixed && !fake) {
    // The average can hide a fake part, so this comes before anything reassuring.
    lines.push(
      `Be careful with this one: ${fakes} of its ${parts.length} pieces ${fakes === 1 ? "sounds" : "sound"} fake, even though the average leans real. Part of the clip may be computer-made. Look at the timeline below.`,
    );
  } else if (unsure) {
    lines.push(
      `This one is too close to call. It leans ${fake ? "fake" : "real"}, but not clearly enough for a verdict. A longer or cleaner recording may help.`,
    );
  } else if (confidence < 0.65) {
    lines.push(`This was a close call, so treat it as a weak ${fake ? "fake" : "real"}.`);
  } else if (fake) {
    lines.push(
      `This voice has ${confidence < 0.9 ? "some" : "strong"} traces the model links to computer-made speech.`,
    );
  } else {
    lines.push(
      `The model found ${confidence < 0.9 ? "few" : "almost no"} traces of computer-made speech in this voice.`,
    );
  }
  if (parts.length > 1 && !(mixed && !fake)) {
    lines.push(
      `Your clip was checked in ${parts.length} pieces and the scores were averaged. ${
        fakes === 0 ? "None" : fakes === parts.length ? "All" : fakes
      } of them ${fakes === 1 ? "leans" : "lean"} fake.`,
    );
  }
  lines.push(
    fake || unsure || mixed
      ? "If this was a call about money or codes, hang up and ring back on a number you already trust."
      : "A real verdict isn't a guarantee. New voice-cloning tools can get past detectors.",
  );
  return lines;
}
