"""Text cleaning utilities."""

import re
from typing import List

HEADER_PATTERNS = [
    r"Science\s*\d*",
    r"Reprint\s*\d{4}-\d{2}",
    r"CHAPTER\s+\d+",
    r"NCERT\s*",
    r"^\d+$",
]
SENTENCE_END = re.compile(r"[.!?:;]$")


def clean_text(text: str) -> str:
    for p in HEADER_PATTERNS:
        text = re.sub(p, "", text, flags=re.IGNORECASE)
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def merge_paragraphs(lines: List[str]) -> List[str]:
    if not lines:
        return []
    paragraphs, current = [], ""
    for line in lines:
        cleaned = clean_text(line)
        if not cleaned:
            continue
        if current and not SENTENCE_END.search(current):
            current += " " + cleaned
        else:
            if current:
                paragraphs.append(current)
            current = cleaned
    if current:
        paragraphs.append(current)
    return paragraphs
