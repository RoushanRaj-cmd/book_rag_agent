from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
import json
import re

class Subsection(BaseModel):
    """A subsection with its content."""
    title: str = Field(description="Title of the subsection (e.g., 'Activity 1.1', 'The Law of Conservation of Mass').")
    content: str = Field(description="The complete, normalized text content for this subsection.")

class NormalizedSection(BaseModel):
    """The fully structured and cleaned content for a textbook section."""
    clean_title: str = Field(description="Clean full title of the section.")
    subsections: list[Subsection] = Field(description="List of coherent subsections.")

output_parser = JsonOutputParser(pydantic_object=NormalizedSection)
format_instructions = output_parser.get_format_instructions()

prompt = ChatPromptTemplate.from_template(
    """
You are cleaning OCR-extracted textbook content from a science NCERT.

Section ID: {section_id}
Raw title: {title}

Blocks (in order):
{blocks}

Your task:
1. Fix broken titles and headings (join fragments, correct casing).
2. Group related paragraphs, activities, questions, and table text into coherent subsections.
3. Normalise activity titles (e.g., "Activity 1.1 – Burning magnesium ribbon").
4. Keep all scientific statements and equations correct.
5. Do not omit any information or question or activity.
6. **RESPOND ONLY WITH THE JSON.** Absolutely no preamble, conversational text, or thought blocks (like <think>).

{format_instructions}
"""
)

llm = ChatGroq(model="qwen/qwen3-32b", temperature=0, max_tokens=10000)

def normalize_section(sec):
    blocks_str = ""
    # Removing input truncation to ensure no information is omitted from the raw text
    for i, b in enumerate(sec["blocks"]):
        text_content = b['text']
        
        label = b.get('label', '')
        if label:
            label_str = f" label={label}"
        else:
            label_str = ""
            
        blocks_str += f"\n[{i}] TYPE:{b['type']}{label_str} TEXT: {text_content}"


    _input = prompt.format_messages(
        section_id=sec.get("section_id", ""),
        title=sec.get("title", ""),
        blocks=blocks_str,
        format_instructions=format_instructions
    )
    
    resp = llm.invoke(_input) 
    
    llm_output = resp.content
    
    try:
        start_index = llm_output.index('{')
        end_index = llm_output.rindex('}')
        cleaned_json_string = llm_output[start_index:end_index+1]
    except ValueError:
        # If braces are not found, the output is truly corrupted
        # Pass the original text to the parser to retain the original error message for debugging
        cleaned_json_string = llm_output

    return output_parser.parse(cleaned_json_string)

if __name__ == "__main__":
    try:
        with open("data/processed/sections_structured.json", "r", encoding="utf-8") as f:
            sections = json.load(f)

        normalized = [normalize_section(sec) for sec in sections]

        with open("data/processed/sections_normalized.json", "w", encoding="utf-8") as f:
            json.dump(normalized, f, ensure_ascii=False, indent=2)
            
        print("Processing complete. Output saved to data/processed/sections_normalized.json")

    except FileNotFoundError:
        print("Error: The file 'data/processed/sections_structured.json' was not found.")
        print("Please ensure the file path is correct and the 'data/processed' directory exists.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")