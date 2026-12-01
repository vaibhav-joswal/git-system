"""Ingestion: load a messy document tree and cut it into chunks that carry metadata.

Supported inputs: Markdown (with YAML front matter), plain text, CSV, HTML and PDF.
The bundled corpus is the public Kubernetes documentation (CC BY 4.0, see
``data/corpus/NOTICE.md``) — real documentation, not a toy set: 400+ pages of
prose interleaved with tables, YAML manifests, Hugo shortcodes, cross references
and deprecation notices.

Design notes
------------
* We keep three texts per chunk: ``text`` (what the user reads and the model is
  asked to ground in), ``header`` (breadcrumb) and ``embed_text`` (header +
  body, used only for scoring). Separating them is what lets us run the
  "contextual chunk headers" experiment in ``docs/experiments.md`` and lets the
  citation UI show clean prose.
* Chunk ids are content-addressed, so re-indexing an unchanged document is a
  no-op and the semantic cache can be invalidated precisely.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

from .tokenize import tokenize

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".csv", ".pdf", ".html", ".htm"}

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_YAML_KV = re.compile(r"^([A-Za-z0-9_]+):\s*(.*)$")
_HUGO_SHORTCODE = re.compile(r"\{\{[<%][^}]*[>%]\}\}")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_HUGO_ANCHOR = re.compile(r"\s*\{#[^}]*\}\s*$")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'])")
_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)


# --------------------------------------------------------------------------- #
# documents
# --------------------------------------------------------------------------- #
@dataclass
class Document:
    doc_id: str
    rel_path: str
    title: str
    text: str
    url: str = ""
    description: str = ""
    weight: int = 0
    content_type: str = ""
    meta: dict[str, str] = field(default_factory=dict)

    @property
    def words(self) -> int:
        return len(self.text.split())


def _parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    match = _FRONT_MATTER.match(raw)
    if not match:
        return {}, raw
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if not line or line.startswith((" ", "-", "#")):
            continue
        kv = _YAML_KV.match(line)
        if kv:
            meta[kv.group(1).strip()] = kv.group(2).strip().strip("\"'")
    return meta, raw[match.end() :]


def _docs_url(rel_path: str) -> str:
    """Map a source path to the public documentation URL (real, clickable citations)."""
    path = rel_path.replace("\\", "/")
    for prefix in ("concepts/", "tasks/", "reference/", "tutorials/"):
        if path.startswith(prefix):
            slug = path[: -len(Path(path).suffix)]
            if slug.endswith("_index"):
                slug = slug[: -len("_index")]
            slug = re.sub(r"\.([a-z]{2})$", "", slug)  # language suffixes like .fr
            return "https://kubernetes.io/docs/" + slug.strip("/") + "/"
    return ""


def clean_markdown(text: str, *, keep_code: bool = True) -> str:
    """Turn Hugo-flavoured Markdown into readable prose without losing facts."""
    text = _HTML_COMMENT.sub(" ", text)
    # {{< glossary_tooltip text="Pods" term_id="pod" >}} -> Pods
    def _tooltip(match: re.Match[str]) -> str:
        body = match.group(0)
        t = re.search(r'text="([^"]*)"', body)
        if t:
            return t.group(1)
        return " "

    text = re.sub(r"\{\{<\s*glossary_tooltip[^}]*>\}\}", _tooltip, text)
    text = re.sub(r"\{\{<\s*([a-z_]+)[^}]*/\s*>\}\}", " ", text)  # self-closing shortcodes
    text = _HUGO_SHORTCODE.sub(" ", text)
    text = re.sub(r"\{\{%[^%]*%\}\}", " ", text)
    text = re.sub(r"\{\{<[^>]*>\}\}", " ", text)

    if keep_code:
        def _fence(match: re.Match[str]) -> str:
            body = match.group(0)[3:-3]
            lang = body.split("\n", 1)[0].strip()
            code = body.split("\n", 1)[1] if "\n" in body else body
            return f"\n[code:{lang or 'text'}]\n{code.rstrip()}\n[/code]\n"

        text = _CODE_FENCE.sub(_fence, text)
        text = re.sub(r"^(\s*)```", r"\1", text, flags=re.MULTILINE)
    else:
        text = _CODE_FENCE.sub(" ", text)

    text = re.sub(r"[ \t]*\{#[A-Za-z0-9_-]+\}[ \t]*$", "", text, flags=re.MULTILINE)
    text = _MD_LINK.sub(r"\1", text)
    text = _HTML_TAG.sub(" ", text)
    text = re.sub(r"^\s*(>\s*)+", "", text, flags=re.MULTILINE)  # blockquote markers
    text = re.sub(r"^\s*[-*+]\s+", "- ", text, flags=re.MULTILINE)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_markdown(path: Path, rel_path: str) -> Document:
    raw = path.read_text(encoding="utf-8", errors="replace")
    meta, body = _parse_front_matter(raw)
    text = clean_markdown(body)
    title = meta.get("title") or _first_heading(body) or path.stem.replace("-", " ").title()
    return Document(
        doc_id=_doc_id(rel_path),
        rel_path=rel_path,
        title=title,
        text=text,
        url=_docs_url(rel_path),
        description=meta.get("description", ""),
        weight=int(meta.get("weight", "0") or 0) if str(meta.get("weight", "0")).isdigit() else 0,
        content_type=meta.get("content_type", ""),
        meta={k: v for k, v in meta.items() if k in {"weight", "content_type", "reviewers", "description", "title"}},
    )


def _first_heading(body: str) -> str:
    for line in body.splitlines():
        m = _HEADING.match(line)
        if m and len(m.group(1)) == 1:
            return _HUGO_ANCHOR.sub("", m.group(2)).strip().strip("#").strip()
    return ""


def _read_pdf(path: Path, rel_path: str) -> Document:
    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover - optional dependency
        raise RuntimeError("pypdf is required to ingest PDFs: pip install pypdf")
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        pages.append(f"\n[p.{i + 1}]\n" + (page.extract_text() or ""))
    return Document(
        doc_id=_doc_id(rel_path),
        rel_path=rel_path,
        title=path.stem.replace("_", " ").title(),
        text=re.sub(r"\n{3,}", "\n\n", "".join(pages)).strip(),
        meta={"pages": str(len(reader.pages))},
    )


def _read_csv(path: Path, rel_path: str) -> Document:
    raw = path.read_text(encoding="utf-8", errors="replace")
    rows = list(csv.reader(io.StringIO(raw)))
    doc = " ".join(" | ".join(cell.strip() for cell in row) for row in rows if row)
    return Document(
        doc_id=_doc_id(rel_path),
        rel_path=rel_path,
        title=path.stem.replace("_", " ").title(),
        text=doc,
        meta={"rows": str(max(0, len(rows) - 1))},
    )


def _read_html(path: Path, rel_path: str) -> Document:
    raw = path.read_text(encoding="utf-8", errors="replace")
    body = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    text = _HTML_TAG.sub(" ", body)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return Document(
        doc_id=_doc_id(rel_path),
        rel_path=rel_path,
        title=path.stem.replace("_", " ").title(),
        text=re.sub(r"\n{3,}", "\n\n", text).strip(),
    )


def _doc_id(rel_path: str) -> str:
    return hashlib.blake2b(rel_path.encode(), digest_size=6).hexdigest()


def load_documents(corpus_dir: Path, *, limit: int | None = None) -> list[Document]:
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.exists():
        raise FileNotFoundError(f"corpus directory not found: {corpus_dir}")
    docs: list[Document] = []
    for path in sorted(corpus_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if path.name.startswith((".", "_")) and path.suffix.lower() not in {".md"}:
            continue
        rel = str(path.relative_to(corpus_dir))
        try:
            if path.suffix.lower() in {".md", ".markdown"}:
                doc = _read_markdown(path, rel)
            elif path.suffix.lower() in {".txt"}:
                doc = Document(
                    doc_id=_doc_id(rel),
                    rel_path=rel,
                    title=path.stem.replace("_", " ").title(),
                    text=path.read_text(encoding="utf-8", errors="replace"),
                )
            elif path.suffix.lower() == ".csv":
                doc = _read_csv(path, rel)
            elif path.suffix.lower() in {".html", ".htm"}:
                doc = _read_html(path, rel)
            else:
                doc = _read_pdf(path, rel)
        except Exception as exc:  # a bad file must never take the pipeline down
            print(f"[ingest] skipping {rel}: {exc}")
            continue
        if len(doc.text.strip()) < 40:
            continue
        docs.append(doc)
        if limit and len(docs) >= limit:
            break
    return docs


# --------------------------------------------------------------------------- #
# chunks
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    rel_path: str
    title: str
    section: str
    header: str
    text: str
    ordinal: int
    url: str = ""
    tokens: list[str] = field(default_factory=list)
    char_start: int = 0

    @property
    def embed_text(self) -> str:
        return f"{self.header}\n{self.text}" if self.header else self.text

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "rel_path": self.rel_path,
            "title": self.title,
            "section": self.section,
            "header": self.header,
            "text": self.text,
            "ordinal": self.ordinal,
            "url": self.url,
        }


def _sections(text: str) -> list[tuple[str, str]]:
    """Split cleaned markdown at H2/H3 boundaries -> [(section_path, body), ...]."""
    out: list[tuple[str, str]] = []
    trail: list[str] = []
    buf: list[str] = []
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m and 2 <= len(m.group(1)) <= 4:
            if buf:
                out.append((" > ".join(trail), "\n".join(buf).strip()))
                buf = []
            level = len(m.group(1))
            while len(trail) >= level - 1:
                trail.pop()
            trail.append(_HUGO_ANCHOR.sub("", m.group(2)).strip().strip("#").strip())
        else:
            buf.append(line)
    if buf:
        out.append((" > ".join(trail), "\n".join(buf).strip()))
    return [(sec, body) for sec, body in out if body]


def _windows(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split on paragraph boundaries into ~max_chars windows with a char overlap."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for para in paras:
        if size + len(para) > max_chars and current:
            chunks.append("\n\n".join(current))
            carry = current[-1] if overlap and len(current[-1]) <= overlap * 2 else ""
            current = [carry] if carry else []
            size = len(carry)
        if len(para) > max_chars * 1.3:
            # A single oversized paragraph (e.g. a long list) is split by sentence so that
            # every chunk stays inside the size budget used by the retriever and the model.
            if current:
                chunks.append("\n\n".join(c for c in current if c))
                current = []
                size = 0
            chunks.extend(_sentence_windows(para, max_chars))
        else:
            current.append(para)
            size += len(para) + 2
    if current:
        chunks.append("\n\n".join(c for c in current if c))
    return [c for c in chunks if c.strip()]


def _sentence_windows(text: str, max_chars: int, overlap_sentences: int = 1) -> list[str]:
    sents = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for sent in sents:
        if size + len(sent) > max_chars and current:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            size = sum(len(s) for s in current)
        current.append(sent)
        size += len(sent) + 1
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if c.strip()]


def chunk_document(
    doc: Document,
    *,
    strategy: str = "structure",
    max_chars: int = 1100,
    overlap: int = 160,
    with_header: bool = True,
) -> list[Chunk]:
    segments: list[tuple[str, str]] = []
    if strategy == "struct+header" or strategy == "structure":
        segments = _sections(doc.text) or [("", doc.text)]
    elif strategy == "sentence":
        segments = [("", doc.text)]
    elif strategy == "fixed":
        segments = [("", doc.text)]
    else:
        raise ValueError(f"unknown chunking strategy: {strategy}")

    chunks: list[Chunk] = []
    ordinal = 0
    for section, body in segments:
        if strategy in {"fixed", "sentence"}:
            pieces = (
                _windows(body, max_chars, overlap)
                if strategy == "fixed"
                else _sentence_windows(body, max_chars)
            )
        else:
            pieces = _windows(body, max_chars, overlap)
        for piece in pieces:
            piece = piece.strip()
            if len(piece) < 80:  # drop stubs such as a lone heading or trailing "See also"
                continue
            header = ""
            if with_header and strategy != "fixed":
                header = " > ".join(p for p in (doc.title, section) if p)
            cid = hashlib.blake2b(f"{doc.rel_path}|{ordinal}|{piece[:120]}".encode(), digest_size=8).hexdigest()
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=doc.doc_id,
                    rel_path=doc.rel_path,
                    title=doc.title,
                    section=section,
                    header=header,
                    text=piece,
                    ordinal=ordinal,
                    url=doc.url,
                    tokens=tokenize(f"{header}\n{piece}" if header else piece),
                    char_start=doc.text.find(piece[:80]) if piece[:80] in doc.text else -1,
                )
            )
            ordinal += 1
    return chunks


def chunk_documents(docs: list[Document], **kwargs) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc, **kwargs))
    return out


# --------------------------------------------------------------------------- #
# table extraction (feeds the SQL tool)
# --------------------------------------------------------------------------- #
def extract_tables(docs: list[Document]) -> list[dict]:
    """Pull Markdown tables out of the corpus so the agent can query them with SQL."""
    tables: list[dict] = []
    for doc in docs:
        lines = doc.text.splitlines()
        i = 0
        section = doc.title
        while i < len(lines):
            m = _HEADING.match(lines[i])
            if m:
                section = _HUGO_ANCHOR.sub("", m.group(2)).strip()
            if lines[i].lstrip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
                header_cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows: list[list[str]] = []
                j = i + 2
                while j < len(lines) and lines[j].lstrip().startswith("|"):
                    cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                    if len(cells) == len(header_cells):
                        rows.append(cells)
                    j += 1
                if header_cells and rows:
                    tables.append(
                        {
                            "table_id": hashlib.blake2b(f"{doc.rel_path}|{i}".encode(), digest_size=6).hexdigest(),
                            "doc_id": doc.doc_id,
                            "rel_path": doc.rel_path,
                            "title": doc.title,
                            "section": section,
                            "columns": header_cells,
                            "rows": rows[:60],
                            "url": doc.url,
                        }
                    )
                i = j
                continue
            i += 1
    return tables
