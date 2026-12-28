import type { Metadata, Viewport } from "next";
import localFont from "next/font/local";
import { DESCRIPTION, PORTFOLIO_URL, SITE_URL, TITLE } from "@/lib/site";
import "./globals.css";

// Archivo has a width axis, so one file gives both the condensed race numbers and the normal-width text.
// Bundled rather than fetched, so builds need no network.
const archivo = localFont({
  src: "../assets/fonts/archivo-latin-wdth-wght-normal.woff2",
  weight: "100 900",
  declarations: [{ prop: "font-stretch", value: "62% 125%" }],
  variable: "--font-archivo",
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
    { media: "(prefers-color-scheme: light)", color: "#8fd0f3" },
    { media: "(prefers-color-scheme: dark)", color: "#114b85" },
  ],
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={archivo.variable}>
      <body>{children}</body>
    </html>
  );
}
