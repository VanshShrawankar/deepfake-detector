import Link from "next/link";
import { LIVE } from "@/lib/results";
import { site } from "@/lib/site";

const links = [
  ["GitHub", site.repo],
  ["LinkedIn", site.linkedin],
  ["Technical report (PDF)", site.report],
  ["Model files", `${site.repo}/releases/tag/model-${LIVE}`],
];

export function Footer() {
  return (
    <footer className="border-t border-line/70">
      <div className="mx-auto grid max-w-6xl gap-10 px-5 py-14 md:grid-cols-[1.4fr_1fr]">
        <div>
          <p className="font-display text-lg font-semibold">{site.name}</p>
          <p className="mt-2 max-w-md text-muted">
            Built by {site.author}. A result here is a hint, never proof. No analytics, no uploads.
          </p>
          <p className="mt-6 text-sm text-muted">
            Detector {LIVE} · code under the <a href={site.licence} className="link">MIT licence</a> · model for
            non-commercial use (CC BY-NC 4.0)
          </p>
        </div>
        <nav aria-label="Footer" className="grid content-start gap-x-8 sm:grid-cols-2">
          {links.map(([label, href]) => (
            <a key={href} href={href} className="py-2 text-muted transition-colors hover:text-ink">{label}</a>
          ))}
          <Link href="/research" prefetch={false} className="py-2 text-muted transition-colors hover:text-ink">Research</Link>
          <Link href="/#limits" prefetch={false} className="py-2 text-muted transition-colors hover:text-ink">Responsible use</Link>
        </nav>
      </div>
    </footer>
  );
}
