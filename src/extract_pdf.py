import fitz 
import re
import os
import textwrap

# Settings
MAX_CHUNK_SIZE = 1800  # Safe limit for LLM (reduce for Groq speed or prompt limits)
SECTION_PATTERNS = [
    r'^CHAPTER \d+',
    r'^\d+[.]\d+',  # Main section/subsections
    r'^Activity \d+[.]\d+',
    r'^QUESTIONS',
    r'^EXERCISES',
    r'^What you have learnt',
    r'^Group Activity'
]
# Merge Activity and Section splits
HEADING_REGEX = re.compile('|'.join(SECTION_PATTERNS), re.MULTILINE)

def clean_text(text):
    # Remove repeated figure/caption artifacts
    text = re.sub(r'(Activity \d+[.]\d+)+', lambda m: m.group(1), text)
    text = re.sub(r'(Figure \d+[.]\d+)+', lambda m: m.group(1), text)
    text = re.sub(r'([\w\d]+)\s*\1+', r'\1', text)  # Deduplicate adjoining words

    # Remove 'Reprint' lines (often present in NCERTs)
    text = re.sub(r'Reprint \d{4}-\d{2}', '', text)

    # Join lines broken inside sentences (except those ending with a period/question mark/exclamation)
    text = re.sub(r'([^\.\?!])\n([^A-Z0-9\n\-])', r'\1 \2', text)
    # Remove stray newlines inside paragraphs
    text = re.sub(r'\n{2,}', '\n\n', text)

    # Purge repeated figure/caption artifacts again for safety
    for rep_item in ["Figure", "Activity", "Table", "Science"]:
        text = re.sub(rf'({rep_item} \d+[.]\d+)+', lambda m: m.group(1), text)

    # Remove non-informative NCERT footer/header lines
    text = re.sub(r'\d{1,4}\s*Science\s*', '', text)
    text = re.sub(r'CHAPTER \d+', '', text)
    return text.strip()

def split_sections(text):
    # Find all section boundaries
    matches = list(re.finditer(HEADING_REGEX, text))
    sections = []
    for idx, m in enumerate(matches):
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        section = text[start:end]
        # Clean up within each section
        section = clean_text(section)
        if len(section) > 50:
            sections.append(section)
    return sections

def chunk_text(text, chunk_size=MAX_CHUNK_SIZE):
    # Split into paragraphs but keep explanations together under the chunk limit
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    chunks = []
    current = ""
    for p in paragraphs:
        if len(current) + len(p) < chunk_size:
            current += ("\n\n" + p) if current else p
        else:
            if current: chunks.append(current.strip())
            current = p
    if current: chunks.append(current.strip())
    return chunks

if __name__ == "__main__":
    import sys
    #PDF_PATH = sys.argv[1]  # e.g. 'data/raw/Chemical-Reactions.pdf'
    OUTPUT_DIR = "data/processed/"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Read PDF and join text
    doc = fitz.open('data/raw/Chemical Reactions.pdf')
    text_pages = [page.get_text("text") for page in doc]
    full_text = "\n".join(text_pages)
    clean_full = clean_text(full_text)
    # Split by section/activity/question/exercise
    sections = split_sections(clean_full)

    # Write out separately chunked files
    for idx, sec in enumerate(sections):
        # Further chunk for LLM if sections are very long (e.g., complex explanations)
        small_chunks = chunk_text(sec, MAX_CHUNK_SIZE)
        for j, chunk in enumerate(small_chunks):
            fname = f"section_{idx+1}_chunk_{j+1}.txt"
            with open(os.path.join(OUTPUT_DIR, fname), "w", encoding="utf-8") as fout:
                fout.write(chunk)
    print(f"Extracted and chunked {len(sections)} sections from the PDF. Chunks are in data/processed/")