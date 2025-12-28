"""Book RAG Agent - PDF extraction with YOLO-based element detection."""
import argparse
import os
import sys
import json

from src.config import RAW_DIR, PROCESSED_DIR, PROJECT_ROOT
from src.extraction.yolo_segmentation import extract_yolo_detections
from src.extraction.pdf_extractor import extract_text_from_pdf
from src.processing.document_structurer import structure_document
from src.rendering.html_renderer import render_to_html


def run_pipeline(pdf_path: str, model_path: str = "best.pt", output_dir: str = None,
                 generate_html: bool = True, verbose: bool = True) -> dict:
    output_dir = output_dir or str(PROCESSED_DIR)
    os.makedirs(output_dir, exist_ok=True)
    doc_name = os.path.splitext(os.path.basename(pdf_path))[0]
    
    if verbose:
        print(f"Processing: {pdf_path}\n{'=' * 50}")
        print("[1/3] Detecting graphical elements...")
    
    detections = extract_yolo_detections(pdf_path, model_path)
    if verbose:
        print(f"      Found {len(detections)} elements")
        print("[2/3] Extracting text...")
    
    pages = extract_text_from_pdf(pdf_path, detections)
    if verbose:
        print(f"      Processed {len(pages)} pages")
        print("[3/3] Structuring document...")
    
    document = structure_document(pages, doc_name)
    
    json_path = os.path.join(output_dir, f"{doc_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(document, f, ensure_ascii=False, indent=2)
    if verbose:
        print(f"\n✓ Saved: {json_path}")
    
    if generate_html:
        html_path = os.path.join(output_dir, f"{doc_name}.html")
        render_to_html(document, html_path)
        if verbose:
            print(f"✓ Saved: {html_path}")
    
    if verbose:
        chapters = document.get("chapters", [])
        sections = sum(len(ch.get("sections", [])) for ch in chapters)
        print(f"\nDone! {len(chapters)} chapters, {sections} sections.")
    
    return document


def parse_args(args=None):
    parser = argparse.ArgumentParser(prog="book_rag_agent",
        description="Extract and structure PDF documents with YOLO-based element detection.")
    parser.add_argument("--pdf", "-p", required=True, help="Input PDF file")
    parser.add_argument("--model", "-m", default="best.pt", help="YOLO model weights")
    parser.add_argument("--output", "-o", help="Output directory")
    parser.add_argument("--no-html", action="store_true", help="Skip HTML generation")
    parser.add_argument("--quiet", "-q", action="store_true", help="Suppress output")
    return parser.parse_args(args)


def resolve_model_path(model_path: str) -> str:
    if os.path.isabs(model_path) and os.path.isfile(model_path):
        return model_path
    project_model = PROJECT_ROOT.parent / model_path
    return str(project_model) if project_model.exists() else model_path


def main(args=None) -> int:
    parsed = parse_args(args)
    
    if not os.path.isfile(parsed.pdf):
        print(f"Error: PDF not found: {parsed.pdf}", file=sys.stderr)
        return 1
    
    model_path = resolve_model_path(parsed.model)
    if not os.path.isfile(model_path):
        print(f"Error: Model not found: {model_path}", file=sys.stderr)
        return 1
    
    try:
        run_pipeline(parsed.pdf, model_path, parsed.output,
                     not parsed.no_html, not parsed.quiet)
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
