import type { Prediction } from "./api";

export function confidenceLabel(confidence: number): string {
  return confidence > 0.99 ? "over 99%" : `${Math.round(confidence * 100)}%`;
}

/** What the result means, in everyday words. */
export function explain({ verdict, leaning, confidence, windows }: Prediction): string[] {
  const fake = leaning === "FAKE";
  const unsure = verdict === "UNSURE";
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
  } else {
    lines.push(
      `The model found ${confidence < 0.9 ? "few" : "almost no"} traces of computer-made speech in this voice.`,
    );
  }
  lines.push(
    fake || unsure
      ? "The orange areas in the picture pushed it most towards fake. They show what the model reacted to, not proof of tampering."
      : "The picture still has some orange. Those areas looked the most fake, but not enough to change the verdict.",
  );
  if (windows > 1) {
    lines.push(
      `Your clip was checked in ${windows} pieces and the scores were averaged. The picture shows the most suspicious piece.`,
    );
  }
  lines.push(
    fake || unsure
      ? "If this was a call about money or codes, hang up and ring back on a number you already trust."
      : "A real verdict isn't a guarantee. New voice-cloning tools can get past detectors.",
  );
  return lines;
}
