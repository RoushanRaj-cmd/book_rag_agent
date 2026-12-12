"""Document structuring - chapters, sections, content hierarchy."""

import re
from typing import Dict, List, Optional

from src.processing.text_cleaner import clean_text, merge_paragraphs

CHAPTER_RE = re.compile(r"^CHAPTER\s+(\d+)", re.IGNORECASE)
SECTION_RE = re.compile(r"^(\d+\.\d+)\s+[A-Z\s]+$")


def create_chapter(id: str, title: str) -> Dict:
    return {"chapter_id": id, "title": title, "sections": []}


def create_section(title: str) -> Dict:
    return {"section_title": title, "content": []}


def is_chapter(text: str) -> Optional[str]:
    m = CHAPTER_RE.match(text)
    return m.group(1) if m else None


def is_section(text: str) -> bool:
    return bool(SECTION_RE.match(text))


def merge_buffer(buffer: List[Dict]) -> List[Dict]:
    result, texts = [], []
    for item in buffer:
        if item["type"] == "paragraph":
            texts.append(item["text"])
        else:
            if texts:
                result.extend({"type": "paragraph", "text": p} for p in merge_paragraphs(texts))
                texts = []
            result.append(item)
    if texts:
        result.extend({"type": "paragraph", "text": p} for p in merge_paragraphs(texts))
    return result


class DocumentBuilder:
    def __init__(self, name: str):
        self.name = name
        self.doc = {"document_title": name, "chapters": []}
        self.chapter = None
        self.section = None
        self.buffer = []
        self.intro = []
        self.in_intro = True

    def flush(self):
        if self.buffer and self.section:
            self.section["content"].extend(merge_buffer(self.buffer))
            self.buffer = []

    def ensure_chapter(self):
        if not self.chapter:
            self.chapter = create_chapter("1", self.name)
            self.doc["chapters"].append(self.chapter)

    def flush_intro(self):
        if not self.intro:
            return
        self.ensure_chapter()
        self.section = create_section("Introduction")
        self.chapter["sections"].append(self.section)
        self.buffer = self.intro[:]
        self.intro = []
        self.flush()
        self.in_intro = False

    def start_chapter(self, id: str, title: str):
        self.flush_intro() if self.in_intro and self.intro else self.flush()
        self.chapter = create_chapter(id, title)
        self.doc["chapters"].append(self.chapter)
        self.section = None

    def start_section(self, title: str):
        self.flush_intro() if self.in_intro and self.intro else self.flush()
        self.ensure_chapter()
        self.section = create_section(title)
        self.chapter["sections"].append(self.section)

    def add(self, item: Dict):
        (self.intro if self.in_intro else self.buffer).append(item)

    def finalize(self) -> Dict:
        if self.in_intro and self.intro:
            self.flush_intro()
        self.flush()
        if not self.doc["chapters"] and self.section:
            self.doc["chapters"] = [create_chapter("1", self.name)]
            self.doc["chapters"][0]["sections"] = [self.section]
        return self.doc


def structure_document(pages: List[Dict], name: str) -> Dict:
    builder = DocumentBuilder(name)
    stream = [item for p in pages for item in p["content"]]

    for item in stream:
        if item["type"] == "paragraph":
            text = clean_text(item["text"])
            if not text:
                continue
            ch_id = is_chapter(text)
            if ch_id:
                builder.start_chapter(ch_id, text)
            elif is_section(text):
                builder.start_section(text)
            else:
                builder.add({"type": "paragraph", "text": text})
        else:
            builder.add(item)

    return builder.finalize()
