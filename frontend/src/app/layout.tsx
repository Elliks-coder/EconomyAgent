import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "FinDeepResearch | AI Financial Deep Research Agent",
  description: "Enterprise-grade AI-powered financial deep research agent with multi-source retrieval and real-time streaming analysis.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-CN">
      <body className="antialiased">
        {children}
      </body>
    </html>
  );
}
