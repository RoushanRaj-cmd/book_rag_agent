"""
Configuration settings for the Book RAG Agent.

All configurable constants are loaded from environment variables with sensible defaults.
Copy .env.example to .env and modify as needed.
"""
from pathlib import Path
from dotenv import load_dotenv
import os
import tempfile

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# Directory Paths
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT.parent / 'data'
RAW_DIR = DATA_DIR / 'raw'
PROCESSED_DIR = DATA_DIR / 'processed'
EXTRACTED_DIR = DATA_DIR / 'extracted'
OUTPUTS_DIR = PROJECT_ROOT.parent / 'outputs'
MODELS_DIR = PROJECT_ROOT.parent / 'models'

# Temp directory for intermediate files
TEMP_DIR = Path(os.getenv('TEMP_DIR', tempfile.gettempdir()))

# =============================================================================
# YOLO Segmentation Settings
# =============================================================================
# Default YOLO model path
DEFAULT_MODEL_PATH = os.getenv('YOLO_MODEL_PATH', 'best.pt')

# Confidence threshold for YOLO detections (0.0 - 1.0)
YOLO_CONFIDENCE = float(os.getenv('YOLO_CONFIDENCE', '0.4'))

# Zoom factor for PDF page rendering (higher = better quality, more memory)
PDF_RENDER_ZOOM = float(os.getenv('PDF_RENDER_ZOOM', '2.5'))

# =============================================================================
# API Credentials (for future RAG features)
# =============================================================================
GROQ_API_KEY = os.getenv('GROQ_API_KEY')
GROQ_API_URL = os.getenv('GROQ_API_URL', 'https://api.groq.com/openai/v1')

OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
OPENAI_API_URL = os.getenv('OPENAI_API_URL', 'https://api.openai.com/v1')

# =============================================================================
# LangChain Settings
# =============================================================================
USE_LANGCHAIN = os.getenv('USE_LANGCHAIN', 'false').lower() in ('1', 'true', 'yes')

# =============================================================================
# Text Chunking Parameters
# =============================================================================
MAX_CHUNK_CHARS = int(os.getenv('MAX_CHUNK_CHARS', '2500'))
OVERLAP_CHARS = int(os.getenv('OVERLAP_CHARS', '200'))

# =============================================================================
# Rendering Settings
# =============================================================================
MERMAID_CLI_CMD = os.getenv('MERMAID_CLI_CMD', 'mmdc')

# =============================================================================
# Class Name Mappings for YOLO
# =============================================================================
YOLO_CLASS_FOLDERS = {
    "image": "images",
    "equation": "equations",
    "table": "tables",
    "activity": "activities"
}