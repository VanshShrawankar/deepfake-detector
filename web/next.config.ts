import type { NextConfig } from "next";

// The browser itself enforces "no audio is sent anywhere": pages may only connect to this site
// and to Hugging Face, where the model file comes from.
const connect = [
  "'self'",
  "https://huggingface.co",
  "https://*.huggingface.co",
  "https://*.hf.co",
  process.env.NEXT_PUBLIC_MODEL_URL && new URL(process.env.NEXT_PUBLIC_MODEL_URL).origin,
].filter(Boolean);

const nextConfig: NextConfig = {
  poweredByHeader: false,
  agentRules: false, // no generated AGENTS.md
  turbopack: {
    rules: { "*.css": { loaders: ["@tailwindcss/turbopack"], as: "*.css" } },
  },
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "X-Frame-Options", value: "DENY" },
          { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
          // Together these let the model use several processor cores.
          { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
          { key: "Cross-Origin-Embedder-Policy", value: "require-corp" },
          ...(process.env.NODE_ENV === "production"
            ? [{ key: "Content-Security-Policy", value: `connect-src ${connect.join(" ")}` }]
            : []),
          { key: "Permissions-Policy", value: "microphone=(self), camera=(), geolocation=()" },
        ],
      },
    ];
  },
};

export default nextConfig;
