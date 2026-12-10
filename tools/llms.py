"""Write the `llms.txt` index and the concatenated `llms-full.txt` corpus.

`llms.txt` follows the llmstxt.org shape: one blockquote summary, then every
document and every implemented atom as a single absolute link, then the source
and licence. `llms-full.txt` is the same corpus flattened into one Markdown
file — README first, then `docs/`, chapter indexes and atom companions in
catalog order — with each source under a heading that links to its published
page.

Everything is read from the repository itself, so this module needs nothing
beyond the standard library.

Usage:
    from tools.llms import write_llms
    write_llms(out, root, SITE, catalog)
"""

from __future__ import annotations

import re
from pathlib import Path

#: `llms-full.txt` should stay ingestible in one request; the full corpus is
#: roughly 6 MB today, so this is a guard rather than a routine truncation.
MAX_FULL_BYTES = 8_000_000
DESCRIPTION_LIMIT = 140

HEADING = re.compile(r"(?m)^#\s+(.+?)\s*$")
LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
CODE = re.compile(r"`([^`]*)`")
EMPHASIS = re.compile(r"\*\*|__|\*|_")
SPACE = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #
def _plain(text: str) -> str:
    """Inline Markdown to text, enough for titles and one-line descriptions."""
    text = LINK.sub(r"\1", text)
    text = CODE.sub(r"\1", text)
    text = EMPHASIS.sub("", text)
    return SPACE.sub(" ", text).strip()


def _clip(text: str, limit: int = DESCRIPTION_LIMIT) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    cut = cut[: cut.rfind(" ")] if " " in cut else cut
    return cut.rstrip(" ,.;:") + "…"


def _first_paragraph(text: str) -> str:
    """The first prose block of a document, clipped for a link description."""
    for block in text.split("\n\n"):
        block = block.strip()
        if not block or block[0] in "#|><" or block.startswith("```"):
            continue
        line = _plain(block)
        if len(line) < 50:
            continue
        return _clip(line)
    return ""


def _title_body(text: str, fallback: str) -> tuple[str, str]:
    """Split off the first H1; the caller supplies its own section heading."""
    match = HEADING.search(text)
    if match is None:
        return fallback, text.strip()
    body = text[: match.start()] + text[match.end() :]
    return _plain(match.group(1)), body.strip()


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def _base(site: dict) -> str:
    return site["url"].rstrip("/") + "/"


def _url(site: dict, path: str) -> str:
    return _base(site) + path.lstrip("/")


def _atom_url(site: dict, chapter: dict, entry: dict) -> str:
    stem = Path(entry["file"]).stem
    return _url(site, f"{chapter['dir']}/{stem}.html")


def _documents(root: Path) -> list[Path]:
    folder = root / "docs"
    if not folder.is_dir():
        return []
    return [p for p in sorted(folder.glob("*.md")) if p.name != "README.md"]


def _published(root: Path, catalog: dict) -> list[tuple[dict, list[tuple[dict, Path]]]]:
    """Chapters with their implemented atoms, in catalog order.

    An atom is implemented when its `.py` and companion `.md` both exist; a
    chapter is published only when its `README.md` does, matching the pages the
    site generator actually emits.
    """
    chapters = []
    for chapter in catalog["chapters"]:
        folder = root / chapter["dir"]
        if not (folder / "README.md").is_file():
            continue
        entries = []
        for entry in chapter["entries"]:
            companion = folder / f"{Path(entry['file']).stem}.md"
            if (folder / entry["file"]).is_file() and companion.is_file():
                entries.append((entry, companion))
        chapters.append((chapter, entries))
    return chapters


def _counts(chapters: list[tuple[dict, list[tuple[dict, Path]]]]) -> tuple[int, int]:
    atoms = sum(len(entries) for _, entries in chapters)
    variants = sum(
        len(entry["variants"]) for _, entries in chapters for entry, _ in entries
    )
    return atoms, variants


# --------------------------------------------------------------------------- #
# llms.txt
# --------------------------------------------------------------------------- #
def _index(root: Path, site: dict, catalog: dict) -> str:
    chapters = _published(root, catalog)
    atoms, variants = _counts(chapters)
    base = _base(site)

    lines = [
        "# MLAtoms",
        "",
        f"> {site['description']}",
        "",
        (
            f"MLAtoms is a NumPy-only reference library: {len(chapters)} chapters, "
            f"{atoms} atoms and {variants:,} named variants. Each atom is one Python "
            "file plus a Markdown companion that derives its update rule, names its "
            "failure modes and says when to reach for it. This index links every "
            "document and every implemented atom; "
            f"[llms-full.txt]({base}llms-full.txt) collects the full text in one file."
        ),
        "",
        "## Documents",
        "",
    ]

    for path in _documents(root):
        text = path.read_text(encoding="utf-8")
        title, _ = _title_body(text, path.stem.replace("-", " ").title())
        description = _first_paragraph(text) or site["description"]
        lines.append(f"- [{title}]({_url(site, f'docs/{path.stem}.html')}) — {description}")

    lines += ["", "## Chapters", ""]
    for chapter, entries in chapters:
        chapter_index = _url(site, chapter["dir"] + "/index.html")
        lines.append(f"### {chapter['id']} · {chapter['title']}")
        lines.append("")
        lines.append(f"*{chapter['tagline']}* — [chapter index]({chapter_index})")
        lines.append("")
        for entry, _ in entries:
            count = len(entry["variants"])
            label = "variant" if count == 1 else "variants"
            lines.append(
                f"- [{entry['name']}]({_atom_url(site, chapter, entry)})"
                f" — {entry['blurb']} ({count} {label})"
            )
        lines.append("")

    lines += [
        "## Source",
        "",
        f"- [Repository]({site['repo']}) — source, issues and the site generator.",
        "",
        "## Licence",
        "",
        f"{site.get('license', 'MIT')} — use it, teach from it, ship it.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# llms-full.txt
# --------------------------------------------------------------------------- #
def _full(root: Path, site: dict, catalog: dict) -> str:
    chapters = _published(root, catalog)
    atoms, variants = _counts(chapters)

    header = (
        "# MLAtoms\n\n"
        f"> {site['description']}\n\n"
        f"One file per algorithm, every variant of it: {len(chapters)} chapters, "
        f"{atoms} atoms, {variants:,} variants. This file concatenates the Markdown "
        "sources in catalog order, README first, and every section heading links to "
        "the published page. Generated by `tools/llms.py`; edit the sources, not "
        "this file.\n\n"
    )

    sources: list[tuple[str | None, str, Path]] = [
        ("README", _url(site, "index.html"), root / "README.md"),
    ]
    for path in _documents(root):
        sources.append((None, _url(site, f"docs/{path.stem}.html"), path))
    for chapter, entries in chapters:
        sources.append(
            (
                None,
                _url(site, f"{chapter['dir']}/index.html"),
                root / chapter["dir"] / "README.md",
            )
        )
        for entry, companion in entries:
            sources.append((None, _atom_url(site, chapter, entry), companion))

    parts = [header]
    size = len(header.encode("utf-8"))
    for heading, url, path in sources:
        text = path.read_text(encoding="utf-8")
        title, body = _title_body(text, heading or url)
        label = heading or title
        section = f"---\n\n## [{label}]({url})\n\n{body}\n\n"
        if size + len(section.encode("utf-8")) > MAX_FULL_BYTES:
            section = (
                f"---\n\n## [{label}]({url})\n\n"
                f"_Body omitted to keep this file under {MAX_FULL_BYTES // 1_000_000} MB; "
                f"read it at <{url}>._\n\n"
            )
        parts.append(section)
        size += len(section.encode("utf-8"))
    return "".join(parts).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def write_llms(out: Path, root: Path, site: dict, catalog: dict) -> list[str]:
    """Write `llms.txt` and `llms-full.txt` into `out`; return their names."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "llms.txt").write_text(_index(root, site, catalog), encoding="utf-8")
    (out / "llms-full.txt").write_text(_full(root, site, catalog), encoding="utf-8")
    return ["llms.txt", "llms-full.txt"]
