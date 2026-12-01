"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import { askQuestion } from "@/lib/bus";
import type { Example } from "@/lib/types";
import { CommandPalette } from "./CommandPalette";
import { SiteHeader } from "./SiteHeader";

export function AppShell({ children }: { children: React.ReactNode }) {
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [examples, setExamples] = useState<Example[]>([]);
  const router = useRouter();
  const pathname = usePathname();

  useEffect(() => {
    api
      .examples()
      .then((payload) => setExamples(payload.examples ?? []))
      .catch(() => setExamples([]));
  }, []);

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setPaletteOpen((open) => !open);
      }
      if (event.key === "/" && !["INPUT", "TEXTAREA"].includes((event.target as HTMLElement)?.tagName)) {
        event.preventDefault();
        setPaletteOpen(true);
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, []);

  const handleAsk = (question: string) => {
    if (pathname !== "/") {
      sessionStorage.setItem("docpilot-pending-question", question);
      router.push("/");
      return;
    }
    askQuestion(question);
  };

  return (
    <>
      <SiteHeader onOpenPalette={() => setPaletteOpen(true)} />
      <main className="mx-auto w-full max-w-[1440px] px-4 pb-24 pt-6 sm:px-6 lg:px-8">{children}</main>
      <footer className="border-t" style={{ borderColor: "var(--line)" }}>
        <div className="mx-auto flex max-w-[1440px] flex-col gap-3 px-4 py-8 text-[12px] text-[var(--fg-faint)] sm:flex-row sm:items-center sm:justify-between sm:px-6 lg:px-8">
          <p>
            DocPilot answers only from the indexed corpus and cites every claim. Corpus:{" "}
            <a
              className="underline decoration-[var(--line-strong)] underline-offset-2 hover:text-[var(--fg-dim)]"
              href="https://github.com/kubernetes/website"
              target="_blank"
              rel="noreferrer"
            >
              Kubernetes documentation
            </a>{" "}
            (CC BY 4.0).
          </p>
          <div className="flex items-center gap-4">
            <Link href="/evaluation" className="hover:text-[var(--fg-dim)]">
              Evaluation report
            </Link>
            <Link href="/system" className="hover:text-[var(--fg-dim)]">
              System status
            </Link>
            <span className="font-mono text-[10.5px]">FastAPI · Next.js</span>
          </div>
        </div>
      </footer>
      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} examples={examples} onAsk={handleAsk} />
    </>
  );
}
