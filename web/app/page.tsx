import Link from "next/link";
import { AttackLab } from "@/components/attack-lab";
import { CutoffExplorer } from "@/components/cutoff-explorer";
import { Detector } from "@/components/detector";
import { HeroWave } from "@/components/hero-wave";
import { HowItWorks } from "@/components/how-it-works";
import { IndianVoices, RecordingCheck } from "@/components/indian-voices";
import { Reveal } from "@/components/motion";
import { AllNumbers, RobustnessExplorer, TestSets } from "@/components/results-charts";
import { Section } from "@/components/section";
import { Caveats, CloningTools } from "@/components/tools-and-caveats";
import { v3Done } from "@/lib/lab";
import { v2Done } from "@/lib/results";
import { site } from "@/lib/site";

const limits = [
  {
    title: "It is not proof",
    text: "No detector is perfect. Never use a result here as your only evidence, and don't accuse anyone because of one score. “Real” doesn't prove that a recording is genuine.",
  },
  {
    title: "It ages",
    text: "New voice-cloning tools appear all the time. Like antivirus software, a detector has to be retrained to keep up, and it is weakest against tools it hasn't trained on.",
  },
  {
    title: "Bad audio confuses it",
    text: "Noise, music, phone lines and heavy compression all make a wrong answer more likely, in both directions.",
  },
  {
    title: "Your audio stays with you",
    text: "The detector runs inside your browser. Clips are never uploaded, and this site has no analytics or trackers. Only check recordings you are allowed to use.",
  },
];

const credits = [
  ["ASVspoof 2019 LA", "https://datashare.ed.ac.uk/handle/10283/3336", "training and testing"],
  ["In-the-Wild", "https://deepfake-total.com/in_the_wild", "training and testing; no clips are shown here"],
  ["OpenSLR 37, 64, 65, 66, 78", "https://www.openslr.org/64/", "real Indian-language voices by Google, CC BY-SA 4.0"],
  ["FLEURS", "https://huggingface.co/datasets/google/fleurs", "real Hindi voices, CC BY 4.0"],
  ["CMU ARCTIC", "http://festvox.org/cmu_arctic/", "real Indian English voices, free licence"],
  ["kNN-VC and OpenVoice V2", "https://github.com/bshall/knn-vc", "converted voices, MIT"],
  ["MMS-TTS", "https://huggingface.co/facebook/mms-tts-hin", "sentences for the clones, CC BY-NC 4.0: non-commercial use only"],
  ["LibriSpeech", "https://www.openslr.org/12/", "real voices, CC BY 4.0"],
  ["wav2vec 2.0", "https://huggingface.co/facebook/wav2vec2-base", "pretrained speech model, Apache 2.0"],
  ["Chatterbox", "https://huggingface.co/ResembleAI/chatterbox", "cloned test voices, MIT"],
  ["Qwen3-TTS", "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base", "cloned voices, Apache 2.0"],
  ["F5-TTS", "https://huggingface.co/SWivid/F5-TTS", "cloned voices, CC BY-NC 4.0: non-commercial use only"],
];

export default function Home() {
  return (
    <main id="main">
      <section className="mx-auto grid max-w-6xl items-center gap-12 px-5 py-16 md:grid-cols-[1.1fr_1fr] md:py-28">
        <div>
          <h1 className="text-5xl leading-[1.03] font-bold tracking-tight sm:text-6xl lg:text-7xl">
            Detect <span className="whitespace-nowrap">AI-cloned</span> voices
          </h1>
          <p className="mt-6 max-w-lg text-lg text-muted">{site.pitch}</p>
          <div className="mt-8 flex flex-wrap gap-3">
            <a href="#try" className="btn btn-main">Try it</a>
            <Link href="/research" prefetch={false} className="btn">Read the research</Link>
          </div>
          <p className="mt-6 text-sm text-muted">Runs in your browser · audio never leaves your device</p>
        </div>
        <HeroWave />
      </section>

      <section id="try" aria-labelledby="try-title" className="mx-auto max-w-3xl px-5 pb-24">
        <h2 id="try-title" className="text-3xl font-bold tracking-tight md:text-4xl">Check a voice</h2>
        <p className="mt-3 mb-8 text-muted">
          The first check downloads the detector (135 MB), so use Wi-Fi on a phone.
        </p>
        <Detector />
      </section>

      <Section id="how" title="How it works" intro="Four steps, all of them on your device.">
        <HowItWorks />
      </Section>

      <Section
        id="results"
        title="How good is it?"
        intro={
          <>
            The equal error rate (EER) is where the detector misses as many fakes as it wrongly flags real
            voices. Lower is better, and 50% is guessing.
            {!v2Done && " Version 2 is still training, so only version 1 has numbers."}
          </>
        }
      >
        <TestSets />
        {v2Done && (
          <Reveal className="mt-20">
            <h3 className="text-2xl font-bold tracking-tight">Which cloning tools fool it?</h3>
            <p className="mt-3 mb-8 max-w-2xl text-muted">
              Error rate (EER) on my 2026 fakes, one cloning tool at a time.
            </p>
            <CloningTools />
          </Reveal>
        )}
        <Reveal className="mt-20">
          <h3 className="text-2xl font-bold tracking-tight">What bad audio does to it</h3>
          <p className="mt-3 mb-8 max-w-2xl text-muted">
            Real scams come through phone lines and noisy rooms. Pick what happens to the sound. Every
            condition uses the same clips from ASVspoof 2019.
          </p>
          <RobustnessExplorer />
        </Reveal>
        <div className="mt-8">
          <AllNumbers />
        </div>
        {v2Done && (
          <Reveal className="mt-20 max-w-3xl">
            <h3 className="mb-6 text-2xl font-bold tracking-tight">Read these numbers with care</h3>
            <Caveats />
          </Reveal>
        )}
      </Section>

      <Section
        id="cutoff"
        title="Move the cutoff yourself"
        intro="The model only gives a score. Someone has to decide where “real” ends and “fake” begins, and every choice trades missed fakes against false alarms."
      >
        <CutoffExplorer />
      </Section>

      <Section
        id="indian"
        title="Indian voices"
        intro={
          <>
            Detectors are mostly trained and tested on English. So I built a test with real and cloned speech in
            six Indian languages and Indian English.
            {!v3Done && " Version 2, the one on this site, never trained on it."}
          </>
        }
      >
        <Reveal>
          <IndianVoices />
        </Reveal>
        <p className="mt-6 max-w-3xl text-muted">
          The clones come from three open-source tools and only copy speakers of public research datasets.
          Chatterbox was never used in training. The clips stay private, so you can&apos;t play them here. The thin
          line on a bar is the 95% range.
        </p>
        <Reveal className="mt-20">
          <h3 className="text-2xl font-bold tracking-tight">Is it the language? No, the recordings</h3>
          <p className="mt-3 mb-8 max-w-3xl text-muted">
            Version 2 calls most real voices in this set fake, so I checked why. Real speakers of the same
            languages from another collection, FLEURS, almost always pass. The trouble comes with the OpenSLR
            recordings that this set is built on. Share of real voices called fake, about 60 clips per bar:
          </p>
          <RecordingCheck />
        </Reveal>
      </Section>

      <Section
        id="attack"
        title="Attack lab"
        intro="A noisy phone line is bad luck. This is on purpose: the model file is public, so an attacker can compute exactly which tiny change to a clip flips the verdict."
      >
        <Reveal>
          <AttackLab />
        </Reveal>
        <p className="mt-6 max-w-3xl text-muted">
          The change is added to the sound itself and is different for every clip. Expect any detector whose model
          is public to have this weakness, unless it was trained against it.
          {!v3Done && " I have prepared a version 3 that is, but it isn't trained yet."}
        </p>
      </Section>

      <Section id="limits" title="Limits and responsible use">
        <div className="grid gap-x-12 gap-y-10 sm:grid-cols-2">
          {limits.map(({ title, text }) => (
            <Reveal key={title}>
              <h3 className="text-xl font-semibold">{title}</h3>
              <p className="mt-2 max-w-prose text-muted">{text}</p>
            </Reveal>
          ))}
        </div>
        <h3 className="mt-16 text-xl font-semibold">Data and models behind this</h3>
        <ul className="mt-4 grid gap-x-12 sm:grid-cols-2">
          {credits.map(([name, href, use]) => (
            <li key={name} className="border-b border-line py-3">
              <a href={href} className="link">{name}</a>
              <span className="text-muted">: {use}</span>
            </li>
          ))}
        </ul>
      </Section>
    </main>
  );
}
