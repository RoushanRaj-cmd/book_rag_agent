"""Text cleaning utilities for PDF extraction."""
import re
from typing import List

HEADER_FOOTER_PATTERNS = [
    r"Science\s*\d*",
    r"Reprint\s*\d{4}-\d{2}",
    r"CHAPTER\s+\d+",
    r"NCERT\s*",
    r"^\d+$"
]

SENTENCE_ENDINGS = re.compile(r"[.!?:;]$")


def remove_headers_footers(text: str) -> str:
    """Remove common header/footer patterns from text."""
    for pattern in HEADER_FOOTER_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    return text


def fix_broken_words(text: str) -> str:
    """Rejoin words broken across lines by hyphenation."""
    return re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)


def normalize_whitespace(text: str) -> str:
    """Collapse multiple whitespace characters into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text: str) -> str:
    """Clean extracted text by removing artifacts and normalizing whitespace."""
    text = remove_headers_footers(text)
    text = fix_broken_words(text)
    return normalize_whitespace(text)


def is_sentence_complete(text: str) -> bool:
    """Check if text ends with sentence-ending punctuation."""
    return bool(SENTENCE_ENDINGS.search(text))


def merge_paragraphs(lines: List[str]) -> List[str]:
    """Merge lines into complete paragraphs based on sentence endings."""
    if not lines:
        return []
    
    paragraphs = []
    current = ""
    
    for line in lines:
        cleaned = clean_text(line)
        if not cleaned:
            continue
        
        if current and not is_sentence_complete(current):
            current += " " + cleaned
        else:
            if current:
                paragraphs.append(current)
            current = cleaned
    
    if current:
        paragraphs.append(current)
    
    return paragraphs
