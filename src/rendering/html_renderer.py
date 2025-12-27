"""
HTML rendering for extracted document data.
"""
from pathlib import Path
from html import escape
from typing import Dict, Union


def _cls_for_section(title: str) -> str:
    """Return CSS class for suspect short section titles."""
    return "suspect-section" if len(title) < 8 else ""


def _cls_for_para(text: str) -> str:
    """Return CSS class for suspect short uppercase paragraphs."""
    t = text.strip()
    if len(t) < 12 and t.isupper():
        return "suspect-para"
    return ""


def render_to_html(data: Dict, output_path: Union[str, Path]) -> None:
    """
    Render structured document data to an HTML preview file.
    
    Args:
        data: Structured document dictionary
        output_path: Path to write the HTML file
    """
    output_path = Path(output_path)
    
    html = []
    html.append("""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>PDF Extraction Preview</title>
<style>
 body { font-family: system-ui, sans-serif; margin: 2rem; line-height: 1.4; }
 h1 { border-bottom: 2px solid #333; padding-bottom: .3rem; }
 h2 { margin-top: 2rem; border-bottom: 1px solid #ccc; }
 h3 { margin-top: 1.5rem; color: #234; }
 p { margin: .3rem 0; }
 figure { border: 1px solid #ddd; padding: .5rem; margin: .5rem 0; }
 figcaption { font-size: .8rem; color: #666; }
 .tag { font-size: .7rem; color: #888; margin-left: .5rem; }
 .suspect-section { background: #fff3cd; }
 .suspect-para { background: #ffecec; }
</style>
</head>
<body>
""")

    html.append(f"<h1>{escape(data.get('document_title', ''))}</h1>")

    for chap in data.get("chapters", []):
        chap_title = chap.get("title", "")
        html.append(f"<h2>Chapter {escape(chap.get('chapter_id', ''))}: {escape(chap_title)}</h2>")
        
        for sec in chap.get("sections", []):
            stitle = sec.get("section_title", "")
            cls = _cls_for_section(stitle)
            html.append(f"<h3 class='{cls}'>{escape(stitle)}</h3>")
            
            for item in sec.get("content", []):
                if item["type"] == "paragraph":
                    t = item.get("text", "")
                    pcls = _cls_for_para(t)
                    html.append(f"<p class='{pcls}'>{escape(t)}</p>")
                elif item["type"] == "element_ref":
                    etype = item.get("element_type", "")
                    eid = item.get("element_id", "")
                    path = item.get("path", "")
                    html.append("<figure>")
                    if path:
                        html.append(f"<img src='{escape(path)}' style='max-width:100%;'>")
                    html.append(
                        f"<figcaption>{escape(etype)} – {escape(eid)}"
                        f"<span class='tag'>[{escape(etype)}]</span></figcaption>"
                    )
                    html.append("</figure>")

    html.append("</body></html>")

    output_path.write_text("\n".join(html), encoding="utf-8")
