import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "./globals.css";

const inter = Inter({ subsets: ["latin"] });

import Providers from "@/lib/providers";
import { Toaster } from "sonner";

export const metadata: Metadata = {
  title: "Cognis | Autonomous Data Science OS",
  description: "Upload a dataset and let the AI Data Scientist do the rest.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark" suppressHydrationWarning>
      <body
        className={`${inter.className} bg-zinc-950 text-zinc-50 antialiased min-h-screen`}
      >
        <Providers>
          {children}
          <Toaster theme="dark" position="bottom-right" />
        </Providers>
      </body>
    </html>
  );
}
