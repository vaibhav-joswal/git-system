import type { NextConfig } from "next";

/**
 * The browser only ever talks to this Next.js server. /api/* is proxied to the FastAPI
 * backend, so the app works unchanged behind the preview proxy, on Vercel, and on localhost.
 */
const API_URL = process.env.API_URL ?? process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  // Preview hosts proxy this dev server under *.e2b.app; without this, Next blocks their
  // asset requests and the preview renders unstyled.
  allowedDevOrigins: ["*.e2b.app", "*.arena.ai", "localhost", "127.0.0.1"],
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: `${API_URL}/api/:path*`,
      },
    ];
  },
  async headers() {
    return [
      {
        source: "/(.*)",
        headers: [
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
        ],
      },
    ];
  },
};

export default nextConfig;
