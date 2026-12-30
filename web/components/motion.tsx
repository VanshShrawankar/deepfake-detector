"use client";

import { domAnimation, LazyMotion, m, MotionConfig } from "framer-motion";

/** Loads only the animation features this site uses, and follows the visitor's motion setting. */
export function Motion({ children }: { children: React.ReactNode }) {
  return (
    <LazyMotion features={domAnimation} strict>
      <MotionConfig reducedMotion="user" transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}>
        {children}
      </MotionConfig>
    </LazyMotion>
  );
}

/** Fades its content in the first time it is scrolled into view. */
export function Reveal({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <m.div
      data-reveal
      className={className}
      initial={{ opacity: 0, y: 20 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "0px 0px -60px 0px" }}
    >
      {children}
    </m.div>
  );
}
