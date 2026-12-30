const steps = [
  {
    title: "Your audio",
    text: "The clip is turned into one clean stream of sound and cut into pieces of 4 seconds.",
    icon: "M4 10v4M8 6v12M12 3v18M16 7v10M20 10v4",
  },
  {
    title: "wav2vec2",
    text: "A model that learned speech from many hours of recordings turns the sound into patterns.",
    icon: "M4 6h4v4H4zM4 14h4v4H4zM16 10h4v4h-4zM8 8l8 3.5M8 16l8-3.5",
  },
  {
    title: "Classifier",
    text: "A small network weighs those patterns. It was trained on real and computer-made voices.",
    icon: "M12 4v16M6 8h12M6 8l-3 6h6zM18 8l-3 6h6z",
  },
  {
    title: "Verdict",
    text: "The scores are averaged into one verdict, with a timeline of each piece. It all happens on your device.",
    icon: "m4 13 5 5L20 6",
  },
];

export function HowItWorks() {
  return (
    <ol className="grid gap-10 md:grid-cols-4 md:gap-0">
      {steps.map((step, i) => (
        <li key={step.title} className="relative flex gap-5 md:block md:pr-8">
          {i < steps.length - 1 && (
            <span
              aria-hidden="true"
              className="absolute top-14 -bottom-10 left-7 w-px bg-line md:top-7 md:right-0 md:bottom-auto md:left-14 md:h-px md:w-auto"
            />
          )}
          <span className="relative grid size-14 shrink-0 place-items-center rounded-full border border-line bg-surface">
            <svg viewBox="0 0 24 24" className="size-6" fill="none" stroke="currentColor"
              strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d={step.icon} />
            </svg>
          </span>
          <div>
            <h3 className="text-xl font-semibold md:mt-5">{step.title}</h3>
            <p className="mt-2 text-muted">{step.text}</p>
          </div>
        </li>
      ))}
    </ol>
  );
}
