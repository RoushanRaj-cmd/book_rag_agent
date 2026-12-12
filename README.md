# Book RAG Agent

[![CI](https://github.com/RoushanRaj-cmd/book_rag_agent/actions/workflows/ci.yml/badge.svg)](https://github.com/RoushanRaj-cmd/book_rag_agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Layout-aware textbook PDF-to-JSON extraction pipeline built for downstream RAG ingestion. Combines **YOLO instance segmentation** (equations, tables, diagrams, activities) with **PyMuPDF mask-filtered text extraction** so embedded figure/equation text is never duplicated in prose chunks while preserving exact reading order.

## Architecture

```mermaid
flowchart LR
    PDF["Textbook PDF"] --> R["PyMuPDF Page Render\n(2.5x Zoom)"]
    R --> YOLO["YOLO Segmentation\nEquations · Tables · Images · Activities"]
    YOLO --> CROPS["Transparent RGBA Crops\ndata/extracted/<class>/"]
    YOLO --> MASK["Pixel-Space Masks\n& PDF Bounding Boxes"]
    PDF --> TXT["PyMuPDF Span Extractor"]
    MASK -->|Suppress Overlapping Spans| TXT
    TXT --> MERGE["Y-Coordinate Interleaving\nText + Element References"]
    MERGE --> BUILD["Hierarchical DocumentBuilder\nChapters -> Sections -> Content"]
    BUILD --> JSON["Structured JSON\n(RAG-Ready)"]
    BUILD --> HTML["HTML Preview Renderer"]
```

## How Mask-Filtered Extraction Works

Standard PDF parsers dump garbled labels from inside diagrams, chemical equations, and multi-column activity boxes directly into body paragraphs. This pipeline avoids that in three steps:

1. **Segmentation & Cropping (`src/extraction/yolo_segmentation.py`):** Renders each page at `2.5x` zoom, runs a custom YOLO segmentation model, and exports transparent RGBA PNG crops grouped by class (`images/`, `equations/`, `tables/`, `activities/`).
2. **Span Suppression (`src/extraction/pdf_extractor.py`):** Maps each PDF text span center into pixel coordinates and drops any span whose center falls inside a detected graphical mask, then interleaves remaining paragraphs and `element_ref` pointers sorted by vertical (`y`) position.
3. **Hierarchical Structuring (`src/processing/`):** Strips recurring page headers/reprint stamps, repairs hyphenated line breaks, merges broken paragraphs, and groups content into nested `chapters -> sections -> content` JSON plus a visual HTML verification report.

## Project Structure

```text
.
├── src/
│   ├── config.py                      # Paths, YOLO thresholds & env configuration
│   ├── main.py                        # CLI entry point (`python -m src.main`)
│   ├── extraction/
│   │   ├── yolo_segmentation.py       # YOLO mask prediction & RGBA asset cropping
│   │   └── pdf_extractor.py           # Mask-filtered PyMuPDF span extractor
│   ├── processing/
│   │   ├── text_cleaner.py            # Header stripping & paragraph reconstruction
│   │   └── document_structurer.py     # Chapter/section JSON tree builder
│   └── rendering/
│       └── html_renderer.py           # Standalone HTML verification renderer
├── tests/                             # Unit tests for masking, cleaning, structuring & HTML
├── Dockerfile
├── .env.example
└── pyproject.toml
```

## Quickstart

### Local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Run extraction with your trained YOLO segmentation weights
python -m src.main \
  --pdf data/raw/chapter.pdf \
  --model models/best.pt \
  --output data/processed
```

### Docker

```bash
docker build -t book-rag-agent .
docker run --rm \
  -v "$PWD/data:/app/data" \
  -v "$PWD/models:/app/models:ro" \
  book-rag-agent --pdf data/raw/chapter.pdf --model models/best.pt
```

## Testing & Linting

```bash
ruff check src tests
pytest -v
```
