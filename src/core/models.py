"""
Data models for the Book RAG Agent pipeline.
"""
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import numpy as np


@dataclass
class Detection:
    """Represents a YOLO detection result for a single element."""
    page: int
    type: str  # "image", "equation", "table", "activity"
    bbox_pdf: tuple  # (x1, y1, x2, y2) in PDF coordinates
    mask_pixel: np.ndarray  # Boolean mask at pixel scale
    zoom: float
    path: str  # Path to saved cropped asset
    element_id: str  # Unique identifier e.g. "p1_image_0"


@dataclass
class ContentItem:
    """Represents a content item (paragraph or element reference) in extracted text."""
    type: str  # "paragraph" | "element_ref"
    text: Optional[str] = None
    element_type: Optional[str] = None
    element_id: Optional[str] = None
    path: Optional[str] = None
    y: Optional[float] = None  # Vertical position for sorting


@dataclass
class PageData:
    """Represents extracted content from a single PDF page."""
    page: int
    content: List[ContentItem] = field(default_factory=list)


@dataclass
class Section:
    """Represents a section within a chapter."""
    section_title: str
    content: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class Chapter:
    """Represents a chapter in the document."""
    chapter_id: str
    title: str
    sections: List[Section] = field(default_factory=list)


@dataclass
class Document:
    """Represents the full structured document."""
    document_title: str
    chapters: List[Chapter] = field(default_factory=list)
