"""Turn a PDF, Markdown or text file into section-aware parent and child chunks.

Steps, in order:
1. Read the text of every page and repair broken characters (`_pages`).
2. Find the section headings and split the document at them (`_sections`).
   The references section is dropped: it is full of other papers' titles, which only add noise.
3. Cut each section into parents of about 2,000 characters, and each parent into children of
   about 500 characters, always at the end of a sentence (`split_text`, `parse`).

Why two sizes: a small child matches a question precisely when searching, but it is too short to
answer from. So the search runs over children, and the LLM is given the parent around the child.
"""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pymupdf

# A line that looks like a heading. Examples it accepts:
# "3.2. Network Architecture", "IV. EXPERIMENTS", "Abstract", "## Method"
_HEADING = re.compile(
    # Numbered: "3", "3.2" or "3.2.1" (or a Roman numeral such as "IV."), then a short title
    # that starts with a capital letter and contains no sentence-ending punctuation.
    r"^(?:(?:[1-9](?:\.[1-9]){0,2}\.?|[IVX]{1,5}\.)\s+[A-Z][^.!?]{2,70}"
    # Or a standard unnumbered section name, or a Markdown heading.
    r"|abstract|introduction|conclusions?|references|acknowledge?ments?|#{1,4}\s+.+)$",
    re.IGNORECASE,
)
# A numbered heading, capturing the title that follows the number.
_NUMBERED = re.compile(r"^(?:[1-9](?:\.[1-9]){0,2}\.?|[IVX]{1,5}\.)\s+(.*)$")
# A line holding only a section number. PDFs often put the number and the title on two lines.
_NUMBER_ONLY = re.compile(r"^(?:[1-9](?:\.[1-9]){0,2}\.?|[IVX]{1,5}\.)$")
# Sections that end the useful text of a paper.
_STOP_SECTIONS = ("references", "acknowledgement", "acknowledgment")
# A hyphenated word such as "second-order".
_COMPOUND = re.compile(r"\b\w+-\w+\b")
# The gap after ".", "!" or "?" when the next sentence starts with a capital, "[" or "(".
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(])")


@dataclass
class Chunk:
    """One child chunk, plus where it came from and the parent passage that contains it."""

    section: str
    page: int
    parent_index: int  # which parent, counted from the start of the document
    text: str  # the small piece that is indexed
    parent: str  # the larger piece the LLM reads


def _is_heading(line: str) -> bool:
    """Decide whether a line is a section heading, rejecting lines that only look like one.

    The pattern alone also matches table rows ("2 Bicubic 28.42 0.8104") and numbered list items
    ("7. In the area of denoising..."). The checks below remove those.
    """
    if not _HEADING.match(line):
        return False
    numbered = _NUMBERED.match(line)
    if numbered:
        title = numbered.group(1)
        if sum(map(str.isdigit, title)) > 2:  # a table row
            return False
        if re.match(r"[1-9]\.[1-9]", line):  # list items and footnotes have no second level
            # A two-level number such as "3.2" is almost always a real subsection.
            return title[0].isupper() and len(title) > 3
        # With one level only, a heading must capitalise most of its longer words.
        words = [w for w in re.findall(r"[^\W\d_]+", title) if len(w) > 3]
        capitalised = sum(w[0].isupper() for w in words)
        return bool(words) and capitalised / len(words) > 0.6
    # Unnumbered names such as "Abstract", and Markdown headings, are accepted as they are.
    return True


def _pages(path: Path) -> list[str]:
    """The text of each page. A Markdown or text file counts as one page."""
    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as pdf:
            pages = [page.get_text() for page in pdf]
    else:
        pages = [path.read_text(encoding="utf-8")]
    # NFKC turns the single character "\ufb01" back into "fi", so keyword search finds "filter".
    return [unicodedata.normalize("NFKC", page) for page in pages]


def _lines(page: str) -> list[str]:
    """Non-empty lines, with a section number rejoined to a title on the next line."""
    joined: list[str] = []
    # Strip each line and skip the empty ones.
    for line in filter(None, (raw.strip() for raw in page.splitlines())):
        # If the previous line was only "3.2" and together they form a heading, merge them.
        if joined and _NUMBER_ONLY.match(joined[-1]) and _is_heading(f"{joined[-1]} {line}"):
            joined[-1] = f"{joined[-1]} {line}"
        else:
            joined.append(line)
    return joined


def _sections(pages: list[str]) -> list[tuple[str, int, str]]:
    """Return (heading, first page, text), dropping references and what they contain."""
    # Text before the first heading (title, authors) goes into "Front matter".
    found: list[tuple[str, int, list[str]]] = [("Front matter", 1, [])]
    for number, page in enumerate(pages, start=1):
        for line in _lines(page):
            if line.startswith("arXiv:"):  # the arXiv stamp printed in the page margin
                continue
            if _is_heading(line):
                # Start a new section. "## Method" is stored as "Method".
                found.append((line.lstrip("# "), number, []))
            else:
                # Add the line to the section that is currently open.
                found[-1][2].append(line)

    # A hyphen at a line end is either a broken word or a real compound such as "second-order".
    # Treat it as a compound when the same pair appears hyphenated elsewhere in the document.
    compounds = {w.lower() for w in _COMPOUND.findall(" ".join(pages))}

    def rejoin(match: re.Match) -> str:
        """Join "net-\\nwork" into "network", but keep "second-\\norder" as "second-order"."""
        pair = f"{match[1]}-{match[2]}"
        return pair if pair.lower() in compounds else match[1] + match[2]

    sections = []
    for heading, page, lines in found:
        # Skip the references and acknowledgements.
        if any(stop in heading.lower() for stop in _STOP_SECTIONS):
            continue
        text = re.sub(r"(\w+)-\n(\w+)", rejoin, "\n".join(lines))
        text = re.sub(r"\s+", " ", text).strip()  # collapse line breaks and repeated spaces
        if len(text) > 40:  # ignore near-empty sections, usually a false heading
            sections.append((heading, page, text))
    return sections


def split_text(text: str, limit: int) -> list[str]:
    """Split on sentence ends into pieces of at most `limit` characters."""
    pieces: list[str] = []
    current = ""  # the piece being filled
    for sentence in _SENTENCE_END.split(text):
        while len(sentence) > limit:  # a run of table cells can be one huge "sentence"
            # Cut the oversized sentence at the last space before the limit.
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit  # no space at all: cut mid-word
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:cut])
            sentence = sentence[cut:].strip()
        if current and len(current) + len(sentence) + 1 > limit:
            # This sentence does not fit, so close the current piece and start a new one.
            pieces.append(current)
            current = sentence
        else:
            # It fits, so add it to the current piece.
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def parse(path: Path, parent_chars: int, child_chars: int) -> list[Chunk]:
    """Read one file and return its child chunks, each carrying its parent passage."""
    chunks = []
    parent_index = 0
    for heading, page, text in _sections(_pages(path)):
        # Parents never cross a section boundary, so each one is about a single topic.
        for parent in split_text(text, parent_chars):
            for child in split_text(parent, child_chars):
                chunks.append(Chunk(heading, page, parent_index, child, parent))
            parent_index += 1
    return chunks
