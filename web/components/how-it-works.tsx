"use client";

import { m } from "framer-motion";

const steps = [
  {
    title: "Your audio",
    text: "The clip becomes one clean 16 kHz stream, cut into pieces of about 4 seconds.",
    icon: "M4 10v4M8 6v12M12 3v18M16 7v10M20 10v4",
  },
  {
    title: "wav2vec 2.0",
    text: "A network that learned speech by listening to many hours of it turns the sound into patterns.",
    icon: "M4 5h4v4H4zM4 15h4v4H4zM16 10h4v4h-4zM8 7l8 4M8 17l8-4",
  },
  {
    title: "Classifier",
    text: "A small network, trained on real and cloned voices, turns those patterns into one score.",
    icon: "M12 4v16M6 8h12M6 8l-3 6h6zM18 8l-3 6h6z",
  },
  {
    title: "Calibrated verdict",
    text: "The scores are averaged and compared with a cutoff chosen on separate clips. Too close to it means “unsure”.",
    icon: "m4 13 5 5L20 6",
  },
];

export function HowItWorks() {
  return (
    <ol className="grid gap-12 md:grid-cols-4 md:gap-0">
      {steps.map((step, i) => (
        <m.li
          key={step.title}
          initial="hidden"
          whileInView="shown"
          viewport={{ once: true, amount: 0.6 }}
          transition={{ delayChildren: i * 0.25 }}
          className="relative flex gap-5 md:block md:pr-8"
        >
          {i < steps.length - 1 && (
            <>
              <m.span
                aria-hidden="true"
                variants={{ hidden: { scaleX: 0 }, shown: { scaleX: 1 } }}
                transition={{ duration: 0.5, delay: i * 0.25 + 0.3 }}
                className="absolute top-8 right-0 left-16 hidden h-px origin-left bg-accent/60 md:block"
              />
              <span aria-hidden="true" className="absolute top-8 right-0 left-16 hidden md:block">
                <span
                  className="pulse-x absolute size-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-accent"
                  style={{ animationDelay: `${i * 0.9}s` }}
                />
              </span>
              <m.span
                aria-hidden="true"
                variants={{ hidden: { scaleY: 0 }, shown: { scaleY: 1 } }}
                transition={{ duration: 0.5, delay: 0.3 }}
                className="absolute top-16 -bottom-12 left-8 w-px origin-top bg-accent md:hidden"
              />
            </>
          )}
          <span className="relative grid size-16 shrink-0 place-items-center rounded-card border border-edge bg-surface shadow-card">
            <svg viewBox="0 0 24 24" className="size-7" fill="none" stroke="currentColor"
              strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <m.path
                d={step.icon}
                variants={{ hidden: { pathLength: 0 }, shown: { pathLength: 1 } }}
                transition={{ duration: 0.9, delay: i * 0.25 }}
              />
            </svg>
          </span>
          <div>
            <h3 className="text-xl font-semibold md:mt-6">{step.title}</h3>
            <p className="mt-2 text-muted">{step.text}</p>
          </div>
        </m.li>
      ))}
    </ol>
  );
}
