"""Small, dependency-free helpers used by the UI and the evaluation module."""

from __future__ import annotations

import hashlib
import html
import re
from pathlib import Path
from typing import Iterable


def compute_file_hash(data: bytes) -> str:
    """Return the SHA-256 hash of raw file bytes.

    The hash identifies a document, so the app can skip re-indexing when the
    same file is already indexed during the current session.
    """
    return hashlib.sha256(data).hexdigest()


def truncate_text(text: str, max_chars: int) -> str:
    """Collapse whitespace and cut the text to at most ``max_chars`` characters."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    cut = collapsed[:max_chars]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,.;:-") + "..."


def format_pages(pages: Iterable[int]) -> str:
    """Return page numbers as a sorted, comma-separated string without repeats."""
    unique = sorted({int(page) for page in pages})
    return ", ".join(str(page) for page in unique)


def load_css(path: str | Path) -> str:
    """Read a CSS file as UTF-8 text."""
    return Path(path).read_text(encoding="utf-8")


def tokenize_words(text: str) -> list[str]:
    """Return lower-case alphabetic words with two or more characters."""
    return [word for word in re.findall(r"[a-zA-Z]+", text.lower()) if len(word) > 1]


def normalize_for_match(text: str) -> str:
    """Lower-case text and remove everything except letters and digits.

    This makes keyword matching tolerant to hyphens, spaces and plural forms,
    for example ``"cross-validation"`` matches ``"cross validation"``.
    """
    return re.sub(r"[^a-z0-9]", "", text.lower())


# Unicode ranges that hold emoji and pictographs. They are removed from model
# answers because the interface must not show emojis.
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001f000-\U0001faff"
    "\U00002600-\U000027bf"
    "\U00002190-\U000021ff"
    "\U00002b00-\U00002bff"
    "\U0000fe0f"
    "\U0000200d"
    "]+",
    flags=re.UNICODE,
)


def strip_emoji(text: str) -> str:
    """Remove emoji and pictograph characters from text."""
    return _EMOJI_PATTERN.sub("", text)


def sanitize_answer(text: str) -> str:
    """Clean a model answer before it is stored or displayed."""
    cleaned = strip_emoji(text.replace("\r\n", "\n"))
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    return cleaned.strip()


def _render_inline(text: str) -> str:
    """Escape HTML and convert inline Markdown (bold, italic, code) to safe tags."""
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*(?!\*)([^*]+?)\*(?!\*)", r"<em>\1</em>", escaped)
    escaped = re.sub(r"`(.+?)`", r"<code>\1</code>", escaped)
    return escaped


def markdown_to_safe_html(text: str) -> str:
    """Convert simple Markdown to safe HTML for custom chat bubbles.

    Raw HTML in the source text is always escaped. Supported blocks are
    paragraphs, bullet lists, numbered lists and headings.
    """
    html_parts: list[str] = []
    paragraph: list[str] = []
    open_list: str | None = None

    def flush_paragraph() -> None:
        if paragraph:
            html_parts.append(f"<p>{_render_inline(' '.join(paragraph))}</p>")
            paragraph.clear()

    def close_list() -> None:
        nonlocal open_list
        if open_list:
            html_parts.append(f"</{open_list}>")
            open_list = None

    def open_new_list(tag: str) -> None:
        nonlocal open_list
        if open_list != tag:
            close_list()
            html_parts.append(f"<{tag}>")
            open_list = tag

    for raw_line in text.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            flush_paragraph()
            close_list()
            continue

        heading = re.match(r"^#{1,6}\s+(.*)$", line)
        bullet = re.match(r"^[-*\u2022]\s+(.*)$", line)
        numbered = re.match(r"^\d+[.)]\s+(.*)$", line)

        if heading:
            flush_paragraph()
            close_list()
            html_parts.append(f"<h4>{_render_inline(heading.group(1))}</h4>")
        elif bullet:
            flush_paragraph()
            open_new_list("ul")
            html_parts.append(f"<li>{_render_inline(bullet.group(1))}</li>")
        elif numbered:
            flush_paragraph()
            open_new_list("ol")
            html_parts.append(f"<li>{_render_inline(numbered.group(1))}</li>")
        else:
            close_list()
            paragraph.append(line)

    flush_paragraph()
    close_list()
    return "".join(html_parts)
