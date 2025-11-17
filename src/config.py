from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT.parent / 'data'
RAW_DIR = DATA_DIR / 'raw'
PROCESSED_DIR = DATA_DIR / 'processed'
OUTPUTS_DIR = PROJECT_ROOT.parent / 'outputs'

GROQ_API_KEY = os.getenv('GROQ_API_KEY')
GROQ_API_URL = os.getenv('GROQ_API_URL', 'https://api.groq.com/v1')
USE_LANGCHAIN = os.getenv('USE_LANGCHAIN', 'false').lower() in ('1', 'true', 'yes')

# chunking params
MAX_CHUNK_CHARS = int(os.getenv('MAX_CHUNK_CHARS', '2500'))
OVERLAP_CHARS = int(os.getenv('OVERLAP_CHARS', '200'))

# mermaid and rendering
MERMAID_CLI_CMD = os.getenv('MERMAID_CLI_CMD', 'mmdc')