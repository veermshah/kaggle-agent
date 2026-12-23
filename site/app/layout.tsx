import type { Metadata, Viewport } from "next";
import localFont from "next/font/local";
import { DESCRIPTION, PORTFOLIO_URL, SITE_URL, TITLE } from "@/lib/site";
import "./globals.css";

// Atkinson Hyperlegible Next: drawn so that similar characters (0/O, 1/l/I, 6/8) can't be confused, which suits
// a page made of long decimals. Bundled rather than fetched, so builds need no network.
const atkinson = localFont({
  src: "../assets/fonts/atkinson-hyperlegible-next-latin-wght-normal.woff2",
  weight: "200 800",
  variable: "--font-atkinson",
  display: "swap",
});

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: TITLE,
  description: DESCRIPTION,
  authors: [{ name: "Veer Shah", url: PORTFOLIO_URL }],
  alternates: { canonical: "/" },
  openGraph: { type: "website", url: "/", siteName: TITLE, title: TITLE, description: DESCRIPTION },
  twitter: { card: "summary_large_image", title: TITLE, description: DESCRIPTION },
};

export const viewport: Viewport = {
  colorScheme: "light dark",
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#ffffff" },
    { media: "(prefers-color-scheme: dark)", color: "#10271f" },
  ],
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={atkinson.variable}>
      <body>{children}</body>
    </html>
  );
}
