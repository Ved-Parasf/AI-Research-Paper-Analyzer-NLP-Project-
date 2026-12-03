"""Small, UI-only text layout helpers. No summarization or source facts are changed."""
from __future__ import annotations

import re

# Some older Qwen outputs put these labels in the middle of a paragraph.
# Separate them for reading without changing or generating scientific claims.
INLINE_LABELS = re.compile(
    r'(?<!\w)(?:\*\*)?(Original Technical Mechanism|Experimental Design|Key Findings|'
    r'Conclusion and Limitations|Research Problem|Proposed Methodology|'
    r'Experimental Setup|Key Results)(?:\*\*)?\s*:\s*(?:\*\*)?',
    re.IGNORECASE,
)
ABBREVIATIONS = re.compile(r'\b(?:Fig|Figs|Eq|Eqn|Dr|Prof|et al|e\.g|i\.e)\.(?=\s)', re.IGNORECASE)


def _chunk_prose(value: str, *, sentence_limit: int = 3) -> list[str]:
    """Make short reading paragraphs from already-generated text (no rewriting)."""
    paragraphs: list[str] = []
    for raw in re.split(r'\n\s*\n', value.strip()):
        text = re.sub(r'\s+', ' ', raw).strip()
        if not text:
            continue
        protected = ABBREVIATIONS.sub(lambda m: m.group().replace('.', '\u00a7'), text)
        sentences = [s.replace('\u00a7', '.').strip() for s in re.split(
            r'(?<=[.!?])\s+(?=[\u201c\u201d"(\[]?[A-Z])', protected
        ) if s.strip()]
        if not sentences:
            continue
        for start in range(0, len(sentences), sentence_limit):
            paragraphs.append(' '.join(sentences[start:start + sentence_limit]))
    return paragraphs


def summary_blocks(value: str, *, sentence_limit: int = 3) -> list[tuple[str, str]]:
    """Return (optional subheading, paragraph) pairs for UI presentation only.

    The source's scientific assertions, numbers, equation symbols and order are
    preserved. UI labels are moved to headings, but no content is added.
    """
    original = str(value or '').strip()
    if not original:
        return []
    pieces = INLINE_LABELS.split(original)
    sections = [(None, pieces[0])]
    sections.extend((pieces[i], pieces[i + 1]) for i in range(1, len(pieces) - 1, 2))
    output: list[tuple[str, str]] = []
    for heading, content in sections:
        for index, paragraph in enumerate(_chunk_prose(content, sentence_limit=sentence_limit)):
            output.append((heading if index == 0 and heading else '', paragraph))
    return output
