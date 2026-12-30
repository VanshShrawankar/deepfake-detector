import type { Metadata } from "next";
import { Bricolage_Grotesque, Geist } from "next/font/google";
import { site } from "@/lib/site";
import "./globals.css";

const heading = Bricolage_Grotesque({ variable: "--font-heading", subsets: ["latin"] });
const body = Geist({ variable: "--font-body", subsets: ["latin"] });

export const metadata: Metadata = {
  title: `${site.name}: detect AI-cloned voices`,
  description: site.pitch,
  openGraph: { title: "Detect AI-cloned voices", description: site.pitch, type: "website" },
  robots: site.launched ? undefined : { index: false, follow: false },
};

// Runs before the first paint, so the page never flashes in the wrong theme.
const themeScript = `(()=>{let t;try{t=localStorage.getItem("theme")}catch{}
document.documentElement.dataset.theme=t==="dark"||t==="light"?t:
matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light"})()`;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${heading.variable} ${body.variable}`} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body className="font-sans antialiased">{children}</body>
    </html>
  );
}
