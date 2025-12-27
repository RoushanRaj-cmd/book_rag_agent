"""Document structuring - parsing chapters, sections, and content hierarchy."""
import re
from typing import List, Dict, Optional

from src.processing.text_cleaner import clean_text, merge_paragraphs

CHAPTER_PATTERN = re.compile(r"^CHAPTER\s+(\d+)", re.IGNORECASE)
SECTION_PATTERN = re.compile(r"^(\d+\.\d+)\s+[A-Z\s]+$")


def create_chapter(chapter_id: str, title: str) -> Dict:
    """Create a new chapter dictionary."""
    return {"chapter_id": chapter_id, "title": title, "sections": []}


def create_section(title: str) -> Dict:
    """Create a new section dictionary."""
    return {"section_title": title, "content": []}


def is_chapter_heading(text: str) -> Optional[str]:
    """Check if text is a chapter heading. Returns chapter ID or None."""
    match = CHAPTER_PATTERN.match(text)
    return match.group(1) if match else None


def is_section_heading(text: str) -> bool:
    """Check if text is a section heading."""
    return bool(SECTION_PATTERN.match(text))


def flatten_pages_to_stream(pages: List[Dict]) -> List[Dict]:
    """Flatten all page content into a single stream of items."""
    stream = []
    for page in pages:
        stream.extend(page["content"])
    return stream


def merge_text_buffer(buffer: List[Dict]) -> List[Dict]:
    """Merge paragraphs in buffer and interleave with non-text items."""
    result = []
    text_lines = []
    
    for item in buffer:
        if item["type"] == "paragraph":
            text_lines.append(item["text"])
        else:
            if text_lines:
                for paragraph in merge_paragraphs(text_lines):
                    result.append({"type": "paragraph", "text": paragraph})
                text_lines = []
            result.append(item)
    
    if text_lines:
        for paragraph in merge_paragraphs(text_lines):
            result.append({"type": "paragraph", "text": paragraph})
    
    return result


class DocumentBuilder:
    """Builds a structured document from a stream of content items."""
    
    def __init__(self, doc_name: str):
        self.doc_name = doc_name
        self.document = {"document_title": doc_name, "chapters": []}
        self.current_chapter = None
        self.current_section = None
        self.content_buffer = []
        self.intro_buffer = []
        self.in_intro = True
    
    def flush_buffer(self):
        """Flush content buffer to current section."""
        if not self.content_buffer or not self.current_section:
            return
        
        merged = merge_text_buffer(self.content_buffer)
        self.current_section["content"].extend(merged)
        self.content_buffer = []
    
    def ensure_chapter_exists(self):
        """Create default chapter if none exists."""
        if not self.current_chapter:
            self.current_chapter = create_chapter("1", self.doc_name)
            self.document["chapters"].append(self.current_chapter)
    
    def flush_intro(self):
        """Flush intro buffer into an Introduction section."""
        if not self.intro_buffer:
            return
        
        self.ensure_chapter_exists()
        intro = create_section("Introduction")
        self.current_chapter["sections"].append(intro)
        self.current_section = intro
        self.content_buffer = self.intro_buffer.copy()
        self.intro_buffer = []
        self.flush_buffer()
        self.in_intro = False
    
    def start_chapter(self, chapter_id: str, title: str):
        """Start a new chapter."""
        if self.in_intro and self.intro_buffer:
            self.flush_intro()
        else:
            self.flush_buffer()
        
        self.current_chapter = create_chapter(chapter_id, title)
        self.document["chapters"].append(self.current_chapter)
        self.current_section = None
    
    def start_section(self, title: str):
        """Start a new section."""
        if self.in_intro and self.intro_buffer:
            self.flush_intro()
        else:
            self.flush_buffer()
        
        self.ensure_chapter_exists()
        self.current_section = create_section(title)
        self.current_chapter["sections"].append(self.current_section)
    
    def add_content(self, item: Dict):
        """Add content item to appropriate buffer."""
        if self.in_intro:
            self.intro_buffer.append(item)
        else:
            self.content_buffer.append(item)
    
    def finalize(self) -> Dict:
        """Finalize and return the completed document."""
        if self.in_intro and self.intro_buffer:
            self.flush_intro()
        
        self.flush_buffer()
        
        if not self.document["chapters"] and self.current_section:
            self.document["chapters"] = [create_chapter("1", self.doc_name)]
            self.document["chapters"][0]["sections"] = [self.current_section]
        
        return self.document


def structure_document(pages_data: List[Dict], doc_name: str) -> Dict:
    """
    Structure extracted page data into a hierarchical document with chapters and sections.
    """
    builder = DocumentBuilder(doc_name)
    stream = flatten_pages_to_stream(pages_data)
    
    for item in stream:
        if item["type"] == "paragraph":
            text = clean_text(item["text"])
            if not text:
                continue
            
            chapter_id = is_chapter_heading(text)
            if chapter_id:
                builder.start_chapter(chapter_id, text)
                continue
            
            if is_section_heading(text):
                builder.start_section(text)
                continue
            
            builder.add_content({"type": "paragraph", "text": text})
        else:
            builder.add_content(item)
    
    return builder.finalize()
