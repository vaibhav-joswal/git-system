import type { ReactNode } from "react";

/**
 * Small, deterministic renderer for DocPilot answers.
 *
 * The backend returns plain text with `**bold**`, `code` and `[n]` citation markers.
 * We deliberately do not ship a markdown library: the answer surface is the most
 * carefully designed part of the UI, and citation chips need to be interactive
 * (clicking one scrolls to and highlights the passage).
 */

type Token = { kind: "text" | "code" | "bold" | "cite" | "unsupported"; value: string };

const PATTERN = /(\*\*[^*]+\*\*|`[^`]+`|\[\d{1,2}\]|\[unsupported\])/g;

function tokenize(input: string): Token[] {
  const tokens: Token[] = [];
  let lastIndex = 0;
  for (const match of input.matchAll(PATTERN)) {
    const index = match.index ?? 0;
    if (index > lastIndex) {
      tokens.push({ kind: "text", value: input.slice(lastIndex, index) });
    }
    const raw = match[0];
    if (raw.startsWith("**")) tokens.push({ kind: "bold", value: raw.slice(2, -2) });
    else if (raw.startsWith("`")) tokens.push({ kind: "code", value: raw.slice(1, -1) });
    else if (raw === "[unsupported]") tokens.push({ kind: "unsupported", value: "unsupported" });
    else tokens.push({ kind: "cite", value: raw.slice(1, -1) });
    lastIndex = index + raw.length;
  }
  if (lastIndex < input.length) tokens.push({ kind: "text", value: input.slice(lastIndex) });
  return tokens;
}

export function inline(text: string, onCite?: (id: number) => void, activeCite?: number | null): ReactNode[] {
  return tokenize(text).map((token, i) => {
    switch (token.kind) {
      case "bold":
        return <strong key={i}>{token.value}</strong>;
      case "code":
        return <code key={i}>{token.value}</code>;
      case "unsupported":
        return (
          <span key={i} className="unsupported" title="No citation resolved for this sentence">
            unsupported
          </span>
        );
      case "cite": {
        const id = Number(token.value);
        return (
          <a
            key={i}
            className={`cite ${activeCite === id ? "is-active" : ""}`}
            href={`#passage-${id}`}
            onClick={(event) => {
              event.preventDefault();
              onCite?.(id);
            }}
            aria-label={`Jump to source ${id}`}
          >
            {id}
          </a>
        );
      }
      default:
        return <span key={i}>{token.value}</span>;
    }
  });
}

/** Split the answer into paragraphs and bullet groups. */
export function blocks(answer: string): { type: "p" | "ul"; content: string[] }[] {
  const trimmed = answer.trim();
  if (!trimmed) return [];
  const paragraphs = trimmed.split(/\n{2,}/);
  const out: { type: "p" | "ul"; content: string[] }[] = [];
  for (const paragraph of paragraphs) {
    const cleaned = paragraph.trim();
    if (!cleaned) continue;
    // Bullets may be separated by newlines or inline by " - " after sentence joining.
    const inlineBullets = cleaned.split(/\s-\s(?=[A-Z0-9`_*])/);
    if (cleaned.startsWith("- ") || (inlineBullets.length > 1 && cleaned.includes(": - "))) {
      const items: string[] = [];
      for (const chunk of inlineBullets) {
        const text = chunk.replace(/^-\s*/, "").trim();
        if (text) items.push(text);
      }
      if (items.length > 1) {
        out.push({ type: "ul", content: items });
        continue;
      }
    }
    if (cleaned.startsWith("- ")) {
      out.push({ type: "ul", content: cleaned.split(/\n- /).map((item) => item.replace(/^-\s*/, "").trim()) });
      continue;
    }
    out.push({ type: "p", content: [cleaned] });
  }
  return out;
}

export function AnswerBody({
  answer,
  onCite,
  activeCite,
}: {
  answer: string;
  onCite?: (id: number) => void;
  activeCite?: number | null;
}) {
  const parsed = blocks(answer);
  return (
    <div className="answer-prose">
      {parsed.map((block, i) =>
        block.type === "ul" ? (
          <ul key={i}>
            {block.content.map((item, j) => (
              <li key={j}>{inline(item, onCite, activeCite)}</li>
            ))}
          </ul>
        ) : (
          <p key={i}>{inline(block.content[0], onCite, activeCite)}</p>
        ),
      )}
    </div>
  );
}
