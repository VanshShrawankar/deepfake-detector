import { AttackLab } from "@/components/attack-lab";
import { CutoffExplorer } from "@/components/cutoff-explorer";
import { Detector } from "@/components/detector";
import { Findings } from "@/components/findings";
import { HeadlineNumbers } from "@/components/headline-numbers";
import { HowItWorks } from "@/components/how-it-works";
import { IndianVoices, RecordingCheck } from "@/components/indian-voices";
import { Reveal } from "@/components/motion";
import { AllNumbers, RobustnessExplorer, TestSets } from "@/components/results-charts";
import { Section } from "@/components/section";
import { Caveats, CloningTools } from "@/components/tools-and-caveats";
import { BySource, ReleaseRule } from "@/components/version-three";
import { AttackTable, DefenceCost, IndianBreakdown, OutsideBenchmarks, V31Comparison, V31Rule } from "@/components/weak-spots";
import { hasWeakSpots, weak } from "@/lib/weakspots";
import { v2Done } from "@/lib/results";
import { site } from "@/lib/site";

const limits = [
  {
    title: "It is not proof",
    text: "No detector is perfect. Never use a result here as your only evidence, and don't accuse anyone because of one score. “Real” doesn't prove that a recording is genuine.",
  },
  {
    title: "It ages, and new sources can break it",
    text: "New voice-cloning tools appear all the time. Like antivirus software, a detector has to be retrained to keep up. On MLAAD, a public test set from other people, every version here is close to guessing.",
  },
  {
    title: "Bad audio confuses it",
    text: "Noise, music, phone lines and heavy compression all make a wrong answer more likely, in both directions.",
  },
  {
    title: "Whose voices were used",
    text: "The clones I made copy only speakers of public research datasets whose licences allow it. They were made for testing and training, and stay private except for the few LibriSpeech-based samples above.",
  },
  {
    title: "It can be attacked",
    text: "The model file is public, so a skilled attacker can prepare a clip that fools it. Don't use it as a security gate.",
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
      <section className="mx-auto max-w-6xl px-5 pt-14 pb-section md:pt-20">
        <div className="mx-auto max-w-3xl text-center">
          <h1 className="text-display font-bold">
            Detect <span className="whitespace-nowrap">AI-cloned</span> voices
          </h1>
          <p className="mx-auto mt-5 max-w-xl text-lead text-muted">{site.pitch}</p>
        </div>
        <div id="try" className="mx-auto mt-10 max-w-3xl scroll-mt-24 md:mt-12">
          <Detector />
          <p className="mt-4 text-center text-sm text-muted">
            Runs in your browser. Your audio never leaves this device.
          </p>
        </div>
        <div className="mt-16 md:mt-24">
          <HeadlineNumbers />
        </div>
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
            {" "}Version 2 runs on this site. Version 3 is an experiment:{" "}
            <a href="#v3" className="link">why it stays one</a>.
          </>
        }
      >
        <TestSets />
        {v2Done && (
          <Reveal className="mt-20 md:mt-24">
            <h3 className="text-heading font-bold">Which cloning tools fool it?</h3>
            <p className="mt-3 mb-8 max-w-2xl text-muted">
              Error rate (EER) on my 2026 fakes, one cloning tool at a time.
            </p>
            <CloningTools />
          </Reveal>
        )}
        <Reveal className="mt-20 md:mt-24">
          <h3 className="text-heading font-bold">What bad audio does to it</h3>
          <p className="mt-3 mb-8 max-w-2xl text-muted">
            Real scams come through phone lines and noisy rooms. Each dot is one version of the detector. Pick a row for the details. Every
            condition uses the same clips from ASVspoof 2019.
          </p>
          <RobustnessExplorer />
        </Reveal>
        <div className="mt-8">
          <AllNumbers />
        </div>
        {v2Done && (
          <Reveal className="mt-20 max-w-3xl">
            <h3 className="mb-6 text-heading font-bold">Read these numbers with care</h3>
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
            {" "}Version 2, the one on this site, never trained on them. Version 3 did, on other speakers.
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
        <Reveal className="mt-20 md:mt-24">
          <h3 className="text-heading font-bold">Is it the language? No, the recordings</h3>
          <p className="mt-3 mb-8 max-w-3xl text-muted">
            Version 2 calls most real voices in this set fake, so I checked why. Real speakers of the same
            languages from another collection, FLEURS, almost always pass. The trouble comes with the OpenSLR
            recordings that this set is built on. Version 3 trained on OpenSLR and accepts both kinds. Share of real
            voices called fake, about 60 clips per bar:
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
          is public to have this weakness. Version 3 practised on attacks, which helps against the quietest changes and
          hardly against louder ones.
        </p>
      </Section>

      <Section
        id="v3"
        title="Version 3: better in most tests, not released"
        intro="Before training it, I fixed a rule: version 3 replaces version 2 only if it passes every check below. It passed seven of eight."
      >
        <Reveal>
          <ReleaseRule />
        </Reveal>
        <p className="mt-6 max-w-3xl text-muted">
          The attack rows are averages over four loudness levels. On In-the-Wild it got one point worse, twice what the rule
          allows, and the 95% range of that change (0.5 to 1.5 points) says it isn&apos;t luck. I didn&apos;t change the rule
          afterwards, so version 2 stays on this site.
        </p>
        <Reveal className="mt-20 md:mt-24">
          <h3 className="text-heading font-bold">Did it learn Indian voices, or these recordings?</h3>
          <p className="mt-3 mb-8 max-w-3xl text-muted">
            Mostly the recordings. Split by collection, the error rate (EER) falls where version 3 had trained on other
            speakers from the same source. On Hindi from FLEURS, which it had never seen, it doesn&apos;t.
          </p>
          <BySource />
        </Reveal>
      </Section>

      {hasWeakSpots && (
        <Section
          id="weak-spots"
          title="Weak spots, tested again"
          intro="Bigger tests for four weak spots: more speakers, test sets no version has seen, text-to-speech fakes, and a larger attack. Version 2 is live. Versions 3 and 3.1 are experiments."
        >
          <Reveal>
            <h3 className="text-heading font-bold">Tests no version has seen: close to guessing</h3>
            <p className="mt-3 mb-8 max-w-3xl text-muted">
              Public sets from other people, fixed before any version was scored and never used for training or a
              cutoff. On MLAAD, 64 text-to-speech tools reading audiobook text, every version scores close to a coin
              flip (about 45% EER, where 50% is guessing). That is the clearest limit of this project: a detector
              trained on a few sources can fail completely on a new one.
            </p>
            <OutsideBenchmarks />
          </Reveal>
          <Reveal className="mt-20 md:mt-24">
            <h3 className="text-heading font-bold">Indian voices, with more speakers and text-to-speech fakes</h3>
            <p className="mt-3 mb-8 max-w-3xl text-muted">
              Now 63 test speakers (36 of them Indian English instead of 2) and fakes from text-to-speech tools as well
              as voice conversion. Text-to-speech fakes are harder to catch than converted voices for every version.
              FLEURS is held out completely. Version 3.1 is a little better there (21.9% to 19.0% EER), but calls many
              more real voices fake, because its cutoff is stricter.
            </p>
            <IndianBreakdown />
          </Reveal>
          <Reveal className="mt-20 md:mt-24">
            <h3 className="text-heading font-bold">Attacks: reduced, not solved</h3>
            <p className="mt-3 mb-8 max-w-3xl text-muted">
              An adaptive attack that plans for MP3, Opus and noise, on 500 real and 500 fake clips, then sent on
              through MP3, a voice note or a phone line. Phone lines and compression wash out many attacks, but not
              all, and version 3.1 is easier to push the other way: to make a real voice look fake. A random input
              defence blocks most quiet attacks, but it roughly doubles the error rate on clean In-the-Wild clips and my 2026 fakes, so it stays off here.
            </p>
            <AttackTable />
            <div className="mt-8">
              <DefenceCost />
            </div>
          </Reveal>
        </Section>
      )}

      {weak.gate && (
        <Section
          id="v3-1"
          title="Version 3.1: better on most tests, not released"
          intro="Its rule was fixed before it was trained: it replaces version 2 only if it passes all eight checks. It passed six."
        >
          <Reveal>
            <V31Rule />
          </Reveal>
          <p className="mt-6 max-w-3xl text-muted">
            It failed two. An attacker can make a real voice look fake more easily (94% of the time against 83%,
            averaged over four loudness levels), and on MLAAD it is 0.7 points worse, more than the 0.5 allowed. Both
            versions are near guessing there anyway. I didn&apos;t change the rule afterwards, so version 2 stays on this
            site.
          </p>
          <Reveal className="mt-20 md:mt-24">
            <h3 className="text-heading font-bold">Version 2 against version 3.1, on the same clips</h3>
            <p className="mt-3 mb-8 max-w-3xl text-muted">
              Version 3.1 has a lower error rate on every test set but one: the second Indian set, where it went from
              22.5% to 26.2%. And its cutoff, chosen to miss at most 2% of fakes on validation clips, calls far more
              real voices fake, for example 17.7% on In-the-Wild against 1.6%.
            </p>
            <V31Comparison />
          </Reveal>
        </Section>
      )}

      <Section
        id="findings"
        title="What I found"
        intro="Nine things I would tell anyone who wants to rely on a deepfake detector, including this one."
      >
        <Findings />
      </Section>

      <Section
        id="limits"
        title="Responsible use and limits"
        intro="Please don't use a result as sole evidence, for or against anyone."
      >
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

      <Section id="about" title="About">
        <div className="grid gap-10 md:grid-cols-[1.35fr_1fr] md:gap-16">
          <div className="max-w-prose space-y-4 text-lead">
            <p>
              I&apos;m {site.author}. I built this detector, its tests and this site to find out whether a deepfake
              detector that looks great on a benchmark survives the real world.
            </p>
            <p className="text-muted">
              Mostly it didn&apos;t, so each version is trained on what broke the last one, and the last one wasn&apos;t good enough to release. The code, notebooks and
              every result table are open.
            </p>
          </div>
          <div className="flex flex-col items-start gap-3">
            <a href={site.repo} className="btn">Code on GitHub</a>
            <a href={site.report} className="btn">Technical report (PDF)</a>
            <a href={site.linkedin} className="btn">LinkedIn</a>
          </div>
        </div>
      </Section>
    </main>
  );
}
