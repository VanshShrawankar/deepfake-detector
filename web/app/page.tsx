import { Detector } from "@/components/detector";
import { HeroGraphic } from "@/components/hero-graphic";
import { HowItWorks } from "@/components/how-it-works";
import { ResultsSection } from "@/components/results";
import { ThemeToggle } from "@/components/theme-toggle";
import { site } from "@/lib/site";

const nav = [
  ["Try it", "#try"],
  ["How it works", "#how"],
  ["Results", "#results"],
  ["Limits", "#limits"],
];

const limits = [
  {
    title: "It makes mistakes",
    text: "No detector is perfect. This is a research prototype, and new voice-cloning tools can fool it. Never use it as your only evidence.",
  },
  {
    title: "Bad audio makes it harder",
    text: "Background noise, music, phone lines and very short clips all make a wrong answer more likely.",
  },
  {
    title: "Your audio stays with you",
    text: "The detector runs inside your browser. Clips are never uploaded, and this site has no trackers or analytics.",
  },
  {
    title: "Use it fairly",
    text: "Only check recordings you're allowed to share. Don't accuse someone of faking a voice because of one result.",
  },
];

export default function Home() {
  return (
    <>
      <header className="sticky top-0 z-10 border-b border-line bg-page/90 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-5">
          <a href="#top" className="font-display text-lg font-bold">
            {site.name}
          </a>
          <div className="flex items-center gap-6">
            <nav aria-label="Sections" className="hidden gap-6 md:flex">
              {nav.map(([label, href]) => (
                <a key={href} href={href} className="text-muted hover:text-ink">
                  {label}
                </a>
              ))}
            </nav>
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main id="top">
        <section className="mx-auto grid max-w-6xl items-center gap-12 px-5 py-16 md:grid-cols-2 md:py-24">
          <div>
            <h1 className="text-5xl leading-[1.05] font-bold tracking-tight sm:text-6xl">
              Detect <span className="whitespace-nowrap">AI-cloned</span> voices
            </h1>
            <p className="mt-5 max-w-md text-lg text-muted">{site.pitch}</p>
            <div className="mt-8 flex flex-wrap gap-3">
              <a href="#try" className="rounded-full border border-ink bg-ink px-6 py-3 font-medium text-page">
                Try it
              </a>
              <a
                href={site.repo}
                className="rounded-full border border-line px-6 py-3 font-medium hover:bg-surface"
              >
                View on GitHub
              </a>
            </div>
          </div>
          <HeroGraphic />
        </section>

        <section id="try" aria-labelledby="try-title" className="mx-auto max-w-3xl px-5 pb-24">
          <h2 id="try-title" className="mb-6 text-3xl font-bold">
            Check a voice
          </h2>
          <Detector />
        </section>

        <Section id="how" title="How it works">
          <HowItWorks />
        </Section>
        <Section id="results" title="Results">
          <ResultsSection />
        </Section>
        <Section id="limits" title="Limits and responsible use">
          <div className="grid gap-x-12 gap-y-8 sm:grid-cols-2">
            {limits.map(({ title, text }) => (
              <div key={title}>
                <h3 className="text-xl font-semibold">{title}</h3>
                <p className="mt-2 max-w-prose text-muted">{text}</p>
              </div>
            ))}
          </div>
        </Section>
      </main>

      <footer className="border-t border-line">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-5 py-8">
          <p>Made by {site.author}</p>
          <div className="flex gap-6">
            <a href={site.github} className="underline underline-offset-4">
              GitHub
            </a>
            {site.linkedin && (
              <a href={site.linkedin} className="underline underline-offset-4">
                LinkedIn
              </a>
            )}
          </div>
        </div>
      </footer>
    </>
  );
}

function Section({ id, title, children }: { id: string; title: string; children: React.ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className="border-t border-line">
      <div className="mx-auto max-w-6xl px-5 py-20">
        <h2 id={`${id}-title`} className="mb-10 text-3xl font-bold">
          {title}
        </h2>
        {children}
      </div>
    </section>
  );
}
