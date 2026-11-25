"""Basic local document export."""

import re
import uuid
from pathlib import Path

import pymupdf
from docx import Document
from openpyxl import Workbook
from pptx import Presentation

from backend.app.core.config import Settings


def export_document(config: Settings, format_name: str, title: str, content: str) -> Path:
    normalized = format_name.lower().lstrip(".")
    if normalized not in {"docx", "xlsx", "pdf", "pptx"}:
        raise ValueError("Unsupported export format.")

    output_dir = config.local_data_dir / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_title = re.sub(r"[^A-Za-z0-9_-]+", "_", title.strip()).strip("_")
    output_path = output_dir / f"{safe_title or 'document'}_{uuid.uuid4().hex[:8]}.{normalized}"

    if normalized == "docx":
        document = Document()
        document.add_heading(title, 0)
        document.add_paragraph(content)
        document.save(output_path)

    elif normalized == "xlsx":
        workbook = Workbook()
        worksheet = workbook.active
        worksheet.title = "Document"
        worksheet["A1"] = title
        worksheet["A2"] = content
        worksheet.column_dimensions["A"].width = 100
        workbook.save(output_path)

    elif normalized == "pdf":
        pdf = pymupdf.open()
        page = pdf.new_page(width=595, height=842)
        page.insert_textbox(
            pymupdf.Rect(50, 50, 545, 792),
            f"{title}\n\n{content}",
            fontsize=11,
        )
        pdf.save(output_path)
        pdf.close()

    else:
        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = content
        presentation.save(output_path)

    return output_path
