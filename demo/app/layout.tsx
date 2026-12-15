import type { Metadata } from "next";

import Nav from "@/components/Nav";

import "./globals.css";

export const metadata: Metadata = {
  title: "Datheon ML Studio — Internship Portfolio",
  description:
    "Four verified machine learning projects from a Datheon ML & Data Science internship: classification, regression, customer churn and NLP sentiment analysis.",
  authors: [{ name: "Ivwananji Silungwe" }],
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <Nav />
        <main>{children}</main>
        <footer className="site-footer">
          <div className="inner">
            <p>
              Datheon ML Studio · Ivwananji Silungwe · Machine Learning &amp; Data Science
              Internship. Metrics shown are exported from the actual Python
              implementations. This is a personal portfolio, not an official Datheon
              product.
            </p>
          </div>
        </footer>
      </body>
    </html>
  );
}
