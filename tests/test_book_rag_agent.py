"""Unit tests for YOLO mask geometry, text cleaning, document structuring, and HTML rendering."""

import numpy as np

from src.extraction.pdf_extractor import (
    create_element_refs,
    group_by_page,
    is_text_inside_detection,
    merge_bboxes,
)
from src.extraction.yolo_segmentation import boxes_overlap, point_inside_mask
from src.main import parse_args
from src.processing.document_structurer import structure_document
from src.processing.text_cleaner import clean_text, merge_paragraphs
from src.rendering.html_renderer import render_to_html


def test_mask_and_bbox_filtering():
    mask = np.zeros((200, 200), dtype=bool)
    mask[40:120, 40:120] = True

    det = {
        "page": 0,
        "type": "equation",
        "bbox_pdf": [20.0, 20.0, 60.0, 60.0],
        "mask_pixel": mask,
        "zoom": 2.0,
        "path": "extracted/equations/p1_equation_0.png",
        "element_id": "p1_equation_0",
    }

    assert boxes_overlap((25, 25, 35, 35), det["bbox_pdf"]) is True
    assert boxes_overlap((100, 100, 120, 120), det["bbox_pdf"]) is False
    assert point_inside_mask((30, 30, 50, 50), mask, zoom=2.0) is True
    assert point_inside_mask((70, 70, 90, 90), mask, zoom=2.0) is False
    assert is_text_inside_detection((30, 30, 50, 50), [det]) is True
    assert is_text_inside_detection((70, 70, 90, 90), [det]) is False
    assert merge_bboxes((10, 20, 30, 40), (5, 25, 50, 35)) == (5, 20, 50, 40)
    assert list(group_by_page([det]).keys()) == [0]
    refs = create_element_refs([det])
    assert refs[0]["element_id"] == "p1_equation_0"


def test_text_cleaning_and_paragraph_merging():
    cleaned = clean_text("NCERT Science 10 Reprint 2024-25  Chemical  reac-\ntions  ")
    assert "NCERT" not in cleaned
    assert "Reprint" not in cleaned
    assert "reactions" in cleaned

    merged = merge_paragraphs(["First part of a sentence", "continues here.", "Second sentence."])
    assert merged == ["First part of a sentence continues here.", "Second sentence."]


def test_structure_and_render_html(tmp_path):
    pages = [
        {
            "page": 1,
            "content": [
                {"type": "paragraph", "text": "1.1 Chemical Equations", "y": 10},
                {"type": "paragraph", "text": "A balanced equation conserves mass.", "y": 30},
                {
                    "type": "element_ref",
                    "element_type": "equation",
                    "element_id": "p1_equation_0",
                    "path": "extracted/equations/p1_equation_0.png",
                    "y": 50,
                },
            ],
        }
    ]
    doc = structure_document(pages, "Chemical Reactions")
    assert doc["document_title"] == "Chemical Reactions"
    assert len(doc["chapters"]) >= 1

    out_html = tmp_path / "preview.html"
    render_to_html(doc, out_html)
    html_text = out_html.read_text(encoding="utf-8")
    assert "Chemical Reactions" in html_text
    assert "p1_equation_0" in html_text


def test_cli_parse_args():
    parsed = parse_args(["--pdf", "sample.pdf", "--model", "models/best.pt", "--no-html"])
    assert parsed.pdf == "sample.pdf"
    assert parsed.model == "models/best.pt"
    assert parsed.no_html is True
