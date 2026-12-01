"use client";

import clsx from "clsx";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { HealthPayload } from "@/lib/types";
import { Logo, Wordmark } from "./Logo";
import { ThemeToggle } from "./ThemeToggle";
import { Dot } from "./ui";

const NAV = [
  { href: "/", label: "Workspace" },
  { href: "/corpus", label: "Corpus" },
  { href: "/evaluation", label: "Evaluation" },
  { href: "/system", label: "System" },
];

export function SiteHeader({ onOpenPalette }: { onOpenPalette: () => void }) {
  const pathname = usePathname();
  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let live = true;
    api
      .health()
      .then((payload) => live && setHealth(payload))
      .catch(() => live && setFailed(true));
    return () => {
      live = false;
    };
  }, []);

  return (
    <header className="sticky top-0 z-40 border-b" style={{ borderColor: "var(--line)" }}>
      <div className="glass">
        <div className="mx-auto flex h-[60px] max-w-[1440px] items-center gap-6 px-4 sm:px-6 lg:px-8">
          <Link href="/" className="flex items-center gap-2.5">
            <Logo />
            <Wordmark />
          </Link>

          <nav className="hidden items-center gap-1 md:flex">
            {NAV.map((item) => {
              const active = item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={clsx(
                    "relative rounded-md px-3 py-1.5 text-[13px] transition-colors",
                    active ? "text-[var(--fg)]" : "text-[var(--fg-dim)] hover:text-[var(--fg)]",
                  )}
                >
                  {item.label}
                  {active && (
                    <span
                      className="absolute inset-x-2.5 -bottom-[13px] h-[1.5px] rounded-full"
                      style={{ background: "var(--color-gold)" }}
                    />
                  )}
                </Link>
              );
            })}
          </nav>

          <div className="ml-auto flex items-center gap-2">
            <div
              className="hidden items-center gap-2 rounded-full px-3 py-1.5 sm:flex"
              style={{ border: "1px solid var(--line)" }}
              title={failed ? "Backend unreachable" : health ? `${health.index.documents} documents indexed` : "checking"}
            >
              <Dot
                color={failed ? "var(--color-rose)" : health ? "var(--color-mint)" : "var(--fg-faint)"}
                pulse={!failed && !!health}
              />
              <span className="label !text-[9.5px] !tracking-[0.12em]">
                {failed ? "api offline" : health ? "index live" : "connecting"}
              </span>
            </div>

            <button
              type="button"
              onClick={onOpenPalette}
              className="hidden items-center gap-2 rounded-full px-3 py-1.5 text-[var(--fg-faint)] transition-colors hover:text-[var(--fg-dim)] sm:flex"
              style={{ border: "1px solid var(--line)" }}
            >
              <span className="label !text-[9.5px]">Search</span>
              <kbd className="num rounded border px-1 text-[10px]" style={{ borderColor: "var(--line-strong)" }}>
                ⌘K
              </kbd>
            </button>

            <ThemeToggle />
          </div>
        </div>
      </div>

      <nav className="flex items-center gap-1 overflow-x-auto border-t px-4 py-2 md:hidden" style={{ borderColor: "var(--line)" }}>
        {NAV.map((item) => {
          const active = item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
          return (
            <Link
              key={item.href}
              href={item.href}
              className={clsx(
                "whitespace-nowrap rounded-full px-3 py-1 text-[12px]",
                active
                  ? "bg-[color-mix(in_oklab,var(--color-gold)_14%,transparent)] text-[var(--color-gold)]"
                  : "text-[var(--fg-dim)]",
              )}
            >
              {item.label}
            </Link>
          );
        })}
      </nav>
    </header>
  );
}
