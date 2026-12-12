"""HTML rendering for extracted documents."""

from html import escape
from pathlib import Path
from typing import Dict, Union


def render_to_html(data: Dict, output_path: Union[str, Path]) -> None:
    output_path = Path(output_path)

    html = [
        """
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
</style>
</head>
<body>
"""
    ]

    html.append(f"<h1>{escape(data.get('document_title', ''))}</h1>")

    for ch in data.get("chapters", []):
        html.append(
            f"<h2>Chapter {escape(ch.get('chapter_id', ''))}: {escape(ch.get('title', ''))}</h2>"
        )
        for sec in ch.get("sections", []):
            html.append(f"<h3>{escape(sec.get('section_title', ''))}</h3>")
            for item in sec.get("content", []):
                if item["type"] == "paragraph":
                    html.append(f"<p>{escape(item.get('text', ''))}</p>")
                elif item["type"] == "element_ref":
                    path = item.get("path", "")
                    etype, eid = item.get("element_type", ""), item.get("element_id", "")
                    html.append("<figure>")
                    if path:
                        html.append(
                            f"<img src='../{escape(Path(path).as_posix())}' "
                            "style='max-width:100%;'>"
                        )
                    html.append(
                        f"<figcaption>{escape(etype)} - {escape(eid)}"
                        f"<span class='tag'>[{escape(etype)}]</span></figcaption>"
                    )
                    html.append("</figure>")

    html.append("</body></html>")
    output_path.write_text("\n".join(html), encoding="utf-8")
