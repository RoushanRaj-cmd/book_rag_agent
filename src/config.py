"""Configuration settings for Book RAG Agent."""

import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT.parent / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTRACTED_DIR = DATA_DIR / "extracted"
OUTPUTS_DIR = PROJECT_ROOT.parent / "outputs"
MODELS_DIR = PROJECT_ROOT.parent / "models"
TEMP_DIR = Path(os.getenv("TEMP_DIR", tempfile.gettempdir()))

# YOLO Settings
DEFAULT_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "best.pt")
YOLO_CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.4"))
PDF_RENDER_ZOOM = float(os.getenv("PDF_RENDER_ZOOM", "2.5"))
YOLO_CLASS_FOLDERS = {
    "image": "images",
    "equation": "equations",
    "table": "tables",
    "activity": "activities",
}

# API Credentials
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = os.getenv("GROQ_API_URL", "https://api.groq.com/openai/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_URL = os.getenv("OPENAI_API_URL", "https://api.openai.com/v1")

# LangChain
USE_LANGCHAIN = os.getenv("USE_LANGCHAIN", "false").lower() in ("1", "true", "yes")

# Text Chunking
MAX_CHUNK_CHARS = int(os.getenv("MAX_CHUNK_CHARS", "2500"))
OVERLAP_CHARS = int(os.getenv("OVERLAP_CHARS", "200"))

# Rendering
MERMAID_CLI_CMD = os.getenv("MERMAID_CLI_CMD", "mmdc")
