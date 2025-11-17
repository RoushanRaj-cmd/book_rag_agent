import re
import json
import os

INPUT_FILE = "data/processed/ncert_clean_text.txt"
OUTPUT_FILE = "data/processed/ncert_structured.json"


# -----------------------------
# 1. Regex Patterns
# -----------------------------

SECTION_RE = re.compile(r"^(\d+\.\d+)\s+(.*)", re.MULTILINE)
ACTIVITY_RE = re.compile(r"Activity\s+(\d+\.\d+)", re.IGNORECASE)
EQUATION_RE = re.compile(r"\(\d+\.\d+\)")     # equation number like (1.1)
EXERCISE_START_RE = re.compile(r"^E X E R C I S E S$", re.MULTILINE)


# -----------------------------
# 2. Read Clean Text
# -----------------------------

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    text = f.read()


# -----------------------------
# 3. Split Into Sections
# -----------------------------

sections = []
section_matches = list(SECTION_RE.finditer(text))

for i, match in enumerate(section_matches):
    sec_id = match.group(1)
    heading = match.group(2).strip()

    start = match.end()
    end = section_matches[i + 1].start() if i + 1 < len(section_matches) else len(text)

    sec_text = text[start:end].strip()

    sections.append({
        "section_id": sec_id,
        "heading": heading,
        "raw_content": sec_text
    })


# -----------------------------
# 4. Extract Activities, Equations, Inline Questions
# -----------------------------

def extract_activities(sec_text):
    activities = []
    blocks = sec_text.split("\n")

    current = None

    for line in blocks:
        m = ACTIVITY_RE.search(line)
        if m:
            if current:
                activities.append(current)
            current = {"activity_id": m.group(1), "lines": []}
        elif current:
            current["lines"].append(line)

    if current:
        activities.append(current)

    return activities


def extract_equations(sec_text):
    eq_list = []
    lines = sec_text.split("\n")

    for line in lines:
        if EQUATION_RE.search(line):     # line contains "(1.x)"
            eq_list.append(line.strip())
    return eq_list


def extract_inline_questions(sec_text):
    return [q.strip() for q in re.findall(r"([^\n]*\?)", sec_text)]


# -----------------------------
# 5. Attach Parsed Details Into Each Section
# -----------------------------

for sec in sections:
    sec_text = sec["raw_content"]

    sec["activities"] = extract_activities(sec_text)
    sec["equations"] = extract_equations(sec_text)
    sec["inline_questions"] = extract_inline_questions(sec_text)

    # Remove heavy raw text to replace with cleaned version later
    sec["content"] = sec_text
    del sec["raw_content"]


# -----------------------------
# 6. Extract Exercises
# -----------------------------

exercises = []
match = EXERCISE_START_RE.search(text)

if match:
    start = match.end()
    exercise_block = text[start:].strip()

    # each question begins with: "1.", "2.", etc.
    q_parts = re.split(r"\n\d+\.\s", exercise_block)

    questions = []
    for q in q_parts[1:]:
        questions.append(q.strip())

    exercises = [{"question_id": i + 1, "text": q} for i, q in enumerate(questions)]


# -----------------------------
# 7. Final JSON Structure
# -----------------------------

output = {
    "chapter_title": "Chemical Reactions and Equations",
    "chapter_number": 1,
    "sections": sections,
    "exercises": exercises
}

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=4, ensure_ascii=False)