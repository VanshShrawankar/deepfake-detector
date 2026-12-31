import { Reveal } from "./motion";

export function Section({
  id,
  title,
  intro,
  children,
}: {
  id: string;
  title: string;
  intro?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className="border-t border-line/70">
      <div className="mx-auto max-w-6xl px-5 py-section">
        <Reveal>
          <h2 id={`${id}-title`} className="max-w-3xl text-title font-bold">
            {title}
          </h2>
          {intro && <p className="mt-5 max-w-2xl text-lead text-muted">{intro}</p>}
        </Reveal>
        <div className="mt-12">{children}</div>
      </div>
    </section>
  );
}
