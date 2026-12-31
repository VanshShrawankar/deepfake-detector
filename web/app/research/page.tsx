import Link from "next/link";
import type { Metadata } from "next";
import { AllNumbers, TestSets } from "@/components/results-charts";
import { Caveats, CloningTools } from "@/components/tools-and-caveats";
import { ReleaseRule } from "@/components/version-three";
import { find, outOf100, percent, results, v2Done, type Test } from "@/lib/results";
import { site } from "@/lib/site";

export const metadata: Metadata = {
  title: "The research",
  description: "How the detector was built and tested, where version 1 fails, and what versions 2 and 3 change.",
};

const contents = [
  ["problem", "The problem"],
  ["method", "The method"],
  ["experiments", "The experiments"],
  ["findings", "What version 1 taught me"],
  ["v2", "What version 2 changes"],
  ["results", "Results"],
  ["v3", "Version 3, the experiment"],
  ["limitations", "Limitations"],
];

const eer = (test: Test) => percent(test.v1?.eer ?? 0);

export default function Research() {
  const gsm = find("gsm_8k");
  const mp3 = find("mp3_low");
  const light = find("noise_20db");
  const loud = find("noise_5db");
  const mine = find("my_fakes");
  const caught = mine.v1?.caught ?? {};

  return (
    <main id="main" className="mx-auto max-w-6xl px-5 py-16 md:py-24">
      <h1 className="max-w-4xl text-display font-bold">
        3% error in the lab. What happens outside it?
      </h1>
      <p className="mt-6 max-w-2xl text-lg text-muted">
        Cloned voices are used in phone scams. I built a detector, then spent most of the project finding out
        where it breaks: other recordings, phone lines, background noise, and voices cloned with this
        year&apos;s tools.
      </p>

      <div className="mt-16 grid gap-12 lg:grid-cols-[13rem_1fr]">
        <nav aria-label="On this page" className="self-start lg:sticky lg:top-24">
          <ol className="space-y-1 border-l border-line">
            {contents.map(([id, title]) => (
              <li key={id}>
                <a href={`#${id}`} className="-ml-px block border-l border-transparent py-1.5 pl-4 text-muted transition-colors hover:border-accent hover:text-ink">
                  {title}
                </a>
              </li>
            ))}
          </ol>
        </nav>

        <article className="min-w-0 space-y-16 text-lg leading-relaxed">
          <Part id="problem" title="The problem">
            <p>
              A few seconds of someone&apos;s voice are now enough to make a computer say anything in it.
              Detectors often look excellent on the benchmark they were built with, but a scam call doesn&apos;t
              sound like a benchmark. It comes through a phone codec, from a noisy room, made with a tool the
              detector has never heard.
            </p>
            <p>
              So the question here isn&apos;t only “how low is the error rate?” but “does it still work on
              audio that is nothing like the training data?”
            </p>
          </Part>

          <Part id="method" title="The method">
            <p>
              The detector starts from <strong>wav2vec 2.0</strong>, a network that learned the structure of
              speech from unlabelled recordings. Its top 4 of 12 layers are fine-tuned very gently, at a
              learning rate 100 times lower than the rest, so it adjusts without forgetting. A small
              classifier on top turns a 4-second window into one score. The score is compared with a cutoff
              chosen on validation clips.
            </p>
            <p>
              Fakes outnumber real clips about nine to one in the training data, so mistakes on real clips
              count more. Results are reported as the <strong>equal error rate (EER)</strong>, because plain
              accuracy would reward a model that simply says “fake” every time.
            </p>
          </Part>

          <Part id="experiments" title="The experiments">
            <ul className="list-disc space-y-3 pl-6 marker:text-accent">
              <li>
                <strong>ASVspoof 2019</strong>, the standard benchmark. The test part contains mostly attack
                types that are missing from the training part.
              </li>
              <li>
                <strong>In-the-Wild</strong>, real and fake clips collected from the internet. Version 1 never
                trained on any of it.
              </li>
              <li>
                <strong>My 2026 fakes</strong>: LibriSpeech speakers that I cloned with Chatterbox, F5-TTS and
                Qwen3-TTS. Real and cloned clips went through the same processing, so the file format
                can&apos;t give the answer away.
              </li>
              <li>
                <strong>Damaged audio</strong>: 10,000 benchmark clips passed through phone and internet
                codecs, MP3 and background noise.
              </li>
            </ul>
          </Part>

          <Part id="findings" title="What version 1 taught me">
            <p>
              On ASVspoof the error rate is <Num>3.15%</Num>. On all of In-the-Wild it is <Num>23.5%</Num>, and on my
              own 2026 fakes it is <Num>{eer(mine)}</Num>, which is no better than guessing. A good benchmark
              score said very little about the real world.
            </p>
            <p>With one fixed cutoff, as in real use, it fails in two opposite ways:</p>
            <div className="grid gap-5 sm:grid-cols-2">
              <Finding title="Compression causes false alarms">
                After a 2G call it calls {outOf100(gsm.v1?.falseAlarms ?? 0)} of 100 real voices fake. After a
                low-quality MP3, {outOf100(mp3.v1?.falseAlarms ?? 0)}.
              </Finding>
              <Finding title="Noise hides the fakes">
                With light noise it misses {outOf100(light.v1?.missedFakes ?? 0)} of 100 fakes. With loud noise,{" "}
                {outOf100(loud.v1?.missedFakes ?? 0)}.
              </Finding>
            </div>
            <p>
              The three cloning tools aren&apos;t equally hard. Version 1 caught{" "}
              {outOf100(caught.f5 ?? 0)}% of the F5-TTS clones, {outOf100(caught.chatterbox ?? 0)}% of the Chatterbox ones
              and only {outOf100(caught.qwen3 ?? 0)}% of the Qwen3-TTS ones.
            </p>
            <p>
              The EER hides much of this, because it quietly picks the best cutoff for each test. That is why
              this site also shows missed fakes and false alarms at the cutoff the detector really uses.
            </p>
          </Part>

          <Part id="v2" title="What version 2 changes">
            <ul className="list-disc space-y-3 pl-6 marker:text-accent">
              <li>
                <strong>Practice on bad audio.</strong> Half of the training clips, real and fake alike, get
                noise, a phone or internet codec, MP3 or a low sample rate.
              </li>
              <li>
                <strong>More kinds of voices.</strong> It also trains on part of In-the-Wild and part of my own
                fakes. The split is by speaker, so nobody in the test was heard in training. Chatterbox clones
                are kept for testing only.
              </li>
              <li>
                <strong>A cutoff with a goal.</strong> It is set to miss at most 2% of fakes on validation
                clips, never on test clips.
              </li>
              <li>
                <strong>“Unsure” is an answer.</strong> Scores very close to the cutoff get no verdict.
              </li>
            </ul>
          </Part>

          <Part id="results" title="Results">
            {v2Done ? (
              <p>
                All versions were tested on exactly the same clips. From version 1 to version 2:{" "}
                {results.tests.map((t) =>
                  t.v1 && t.v2 ? (
                    <span key={t.id}>
                      {t.title}: EER from <Num>{percent(t.v1.eer)}</Num> to <Num>{percent(t.v2.eer)}</Num>.{" "}
                    </span>
                  ) : null,
                )}
                The small change on ASVspoof could be luck; the other two are far larger than that. Version 3&apos;s
                bars are explained below.
              </p>
            ) : (
              <p>
                Version 2 is still training. Its numbers will appear here once both versions have been tested on
                exactly the same clips. The In-the-Wild numbers below cover only the 16 speakers kept apart for
                that comparison, so they differ from the {percent(0.2354)} above, which covers all 54.
              </p>
            )}
            <div className="text-base">
              <TestSets stacked />
              {v2Done && (
                <div className="mt-10">
                  <h3 className="mb-2 text-xl font-semibold">One cloning tool at a time</h3>
                  <p className="mb-5 text-muted">Error rate (EER) on my 2026 fakes.</p>
                  <CloningTools stacked />
                </div>
              )}
              <div className="mt-6">
                <AllNumbers />
              </div>
            </div>
          </Part>

          <Part id="v3" title="Version 3, the experiment">
            <p>
              Version 3 continues from version 2. It adds Indian speakers and practises on attacked clips. I fixed the rule for
              releasing it before training: better on Indian voices and against attacks, and at most 0.5 points worse on the
              three older tests.
            </p>
            <div className="text-base">
              <ReleaseRule />
            </div>
            <p>
              It failed on In-the-Wild, so it isn&apos;t the detector on this site. The gain on Indian voices also shrinks when
              you look closer: it comes from the collections version 3 had trained on, with other speakers. On Hindi clips from
              a collection it had never seen, the error rate didn&apos;t fall.
            </p>
          </Part>

          <Part id="limitations" title="Limitations">
            {v2Done && <Caveats />}
            <ul className="list-disc space-y-3 pl-6 marker:text-accent">
              <li>
                On my set of Indian voices, version 2 calls 56% of real people fake. The recordings cause that, not
                the languages: see <Link href="/#indian" className="link">Indian voices</Link>. Children&apos;s voices are
                untested.
              </li>
              <li>
                Someone who has the model can change a clip slightly so that the verdict flips: see the{" "}
                <Link href="/#attack" className="link">attack lab</Link>.
              </li>
              <li>
                Benchmarks have shortcuts, such as the length of silences, so a low error rate there is weak
                evidence by itself.
              </li>
              <li>
                Version 2 practises on the same kinds of damage it is tested on, which flatters it. White noise
                was left out of its training as a fairer check.
              </li>
              <li>A detector is never finished. New tools will need new training data.</li>
            </ul>
            <p>
              The code, the notebooks and the full tables are{" "}
              <a href={site.repo} className="link">on GitHub</a>.
            </p>
          </Part>
        </article>
      </div>
    </main>
  );
}

function Part({ id, title, children }: { id: string; title: string; children: React.ReactNode }) {
  return (
    <section aria-labelledby={id} className="max-w-3xl space-y-5">
      <h2 id={id} className="scroll-mt-24 text-title font-bold">
        {title}
      </h2>
      {children}
    </section>
  );
}

function Num({ children }: { children: React.ReactNode }) {
  return <strong className="font-mono text-[0.95em] text-accent">{children}</strong>;
}

function Finding({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="card p-6 text-base">
      <h3 className="text-lg font-semibold">{title}</h3>
      <p className="mt-2 text-muted">{children}</p>
    </div>
  );
}
