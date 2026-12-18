import type { Metadata } from 'next';
import Script from 'next/script';
import './globals.css';

export const metadata: Metadata = {
  title: 'PathoSim — Evidence-Linked Scientific Intelligence Platform',
  description:
    'Precision research instrumentation unifying W3C PROV-O evidence graphs, SHA-256 biological sequence versioning, 3Dmol.js macromolecular structures, NIH HRA 3D anatomy, and SciPy numerical computing.',
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap"
        />
      </head>
      <body className="min-h-screen bg-[#050811] text-slate-200 antialiased selection:bg-cyan-500/30 selection:text-cyan-100">
        {children}
        <Script src="/3Dmol-min.js" strategy="afterInteractive" />
      </body>
    </html>
  );
}
