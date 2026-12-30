import { site } from "@/lib/site";

export function Footer() {
  return (
    <footer className="border-t border-line">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-5 py-10">
        <p>Built by {site.author}</p>
        <div className="flex gap-6">
          <a href={site.repo} className="link py-2">
            GitHub
          </a>
          <a href={site.linkedin} className="link py-2">
            LinkedIn
          </a>
        </div>
      </div>
    </footer>
  );
}
