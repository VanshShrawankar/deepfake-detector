import type { Metadata, Viewport } from "next";
import { Inter, JetBrains_Mono, Space_Grotesk } from "next/font/google";
import { Footer } from "@/components/footer";
import { Header } from "@/components/header";
import { Motion } from "@/components/motion";
import { site } from "@/lib/site";
import "./globals.css";

const heading = Space_Grotesk({ variable: "--font-heading", subsets: ["latin"] });
const body = Inter({ variable: "--font-body", subsets: ["latin"] });
const numbers = JetBrains_Mono({ variable: "--font-numbers", subsets: ["latin"], preload: false });

export const metadata: Metadata = {
  title: { default: `${site.name}: detect AI-cloned voices`, template: `%s | ${site.name}` },
  description: site.pitch,
  openGraph: { title: "Detect AI-cloned voices", description: site.pitch, type: "website" },
  robots: site.launched ? undefined : { index: false, follow: false },
};

export const viewport: Viewport = { themeColor: "#07090c", colorScheme: "dark" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      className={`${heading.variable} ${body.variable} ${numbers.variable}`}
      data-scroll-behavior="smooth"
    >
      <head>
        <noscript>
          <style>{"[data-reveal]{opacity:1!important;transform:none!important}"}</style>
        </noscript>
      </head>
      <body id="top" className="font-sans antialiased">
        <a href="#main" className="btn btn-main fixed top-2 left-2 z-50 -translate-y-20 focus:translate-y-0">
          Skip to content
        </a>
        <Motion>
          <Header />
          {children}
          <Footer />
        </Motion>
      </body>
    </html>
  );
}
