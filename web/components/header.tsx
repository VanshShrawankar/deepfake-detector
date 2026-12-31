"use client";

import Link from "next/link";
import { useRef } from "react";
import { site } from "@/lib/site";

const nav = [
  ["Detector", "/#try"],
  ["How it works", "/#how"],
  ["Results", "/#results"],
  ["Indian voices", "/#indian"],
  ["Attack lab", "/#attack"],
  ["Responsible use", "/#limits"],
  ["Research", "/research"],
  ["About", "/#about"],
];

export function Header() {
  const menu = useRef<HTMLDetailsElement>(null);
  const links = (className: string) =>
    nav.map(([label, href]) => (
      <Link
        key={href}
        href={href}
        prefetch={false}
        className={className}
        onClick={() => menu.current?.removeAttribute("open")}
      >
        {label}
      </Link>
    ));
  return (
    <header className="sticky top-0 z-30 border-b border-line/70 bg-page/85 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-5">
        <Link href="/#top" prefetch={false} className="flex items-center gap-2.5 py-2 font-display text-lg font-bold whitespace-nowrap">
          <svg viewBox="0 0 24 24" className="size-6" fill="none" strokeWidth="2.5" strokeLinecap="round" aria-hidden="true">
            <path d="M3 10v4M7.5 7v10" stroke="currentColor" />
            <path d="M12 4v16" className="stroke-accent" />
            <path d="M16.5 7v10M21 10v4" className="stroke-fake" />
          </svg>
          {site.name}
        </Link>
        <nav aria-label="Main" className="hidden gap-5 text-sm lg:flex xl:gap-7">
          {links("py-2 text-muted whitespace-nowrap transition-colors hover:text-ink")}
        </nav>
        <details ref={menu} className="group lg:hidden">
          <summary className="btn min-h-11 list-none px-4 py-2 text-sm [&::-webkit-details-marker]:hidden">
            Menu
          </summary>
          <nav
            aria-label="Main, small screen"
            className="absolute inset-x-0 top-16 flex flex-col border-b border-line bg-surface px-5 py-3"
          >
            {links("py-3 text-lg")}
          </nav>
        </details>
      </div>
    </header>
  );
}
