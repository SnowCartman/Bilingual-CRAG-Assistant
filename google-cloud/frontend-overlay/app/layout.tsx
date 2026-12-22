import type { Metadata } from "next";
import "./globals.css";
import "./cloud.css";
import { ThemeProvider } from "@/components/theme-provider";

// Same layout as frontend/app/layout.tsx plus the home-screen settings for iPad
// and a noindex marker, because this deployment is private.
export const metadata: Metadata = {
  title: "Bilingual German-Russian Language Learning Assistant",
  description: "RAG-powered DE/RU language tutor with citations, cache, and CRAG fallback.",
  robots: { index: false, follow: false },
  appleWebApp: { capable: true, title: "DE-RU", statusBarStyle: "default" },
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="de" className="h-full" suppressHydrationWarning>
      <body className="min-h-full flex flex-col antialiased">
        <ThemeProvider
          attribute="class"
          defaultTheme="light"
          enableSystem={false}
          disableTransitionOnChange
        >
          {children}
        </ThemeProvider>
      </body>
    </html>
  );
}
