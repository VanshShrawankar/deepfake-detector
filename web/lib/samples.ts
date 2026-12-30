import data from "@/data/samples.json";

export type Sample = {
  id: string;
  file: string;
  seconds: number;
  truth: "REAL" | "FAKE";
  speaker: string;
  maker: string | null;
};

/** Written by scripts/publish_samples.py. */
export const samples = data.clips as Sample[];

export async function sampleFile(sample: Sample): Promise<File> {
  const response = await fetch(`/samples/${sample.file}`);
  if (!response.ok) throw new Error(`${sample.file}: ${response.status}`);
  return new File([await response.blob()], `Voice ${sample.id.toUpperCase()}.wav`, { type: "audio/wav" });
}
