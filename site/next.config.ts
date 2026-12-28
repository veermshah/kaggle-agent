import path from "node:path";
import type { NextConfig } from "next";

const securityHeaders = [
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "X-Frame-Options", value: "DENY" },
  { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
  { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
  { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
];

const nextConfig: NextConfig = {
  poweredByHeader: false,
  // The repository root is a Python project; keep Next from guessing a workspace root above site/.
  turbopack: { root: path.join(__dirname) },
  async headers() {
    // The page's Content-Security-Policy needs a fresh nonce per request, so it is set in proxy.ts.
    return [{ source: "/:path*", headers: securityHeaders }];
  },
};

export default nextConfig;
