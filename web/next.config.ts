import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "export", // plain files, no server. The security headers are in vercel.json.
  agentRules: false, // no generated AGENTS.md
  turbopack: {
    rules: { "*.css": { loaders: ["@tailwindcss/turbopack"], as: "*.css" } },
  },
};

export default nextConfig;
