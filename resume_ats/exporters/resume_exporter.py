"""ATS-safe PDF, DOCX, and HTML resume exporters with pure-Python fallbacks."""

from __future__ import annotations

import html
import io
import textwrap
import zipfile
from xml.sax.saxutils import escape as xml_escape


def _wrap_markdown_lines(markdown_text: str, width: int = 86) -> list[tuple[str, str]]:
    """Convert Markdown lines into tagged (kind, text) layout lines."""
    styled: list[tuple[str, str]] = []
    for raw in markdown_text.splitlines():
        line = raw.strip()
        if not line:
            styled.append(("blank", ""))
        elif line.startswith("# "):
            styled.append(("h1", line[2:].strip()))
        elif line.startswith("## "):
            styled.append(("h2", line[3:].strip().upper()))
        elif line.startswith("### "):
            styled.append(("h3", line[4:].strip()))
        elif line.startswith(("- ", "* ")):
            content = line[2:].strip()
            wrapped = textwrap.wrap(content, width=width - 4) or [content]
            for idx, chunk in enumerate(wrapped):
                prefix = "- " if idx == 0 else "  "
                styled.append(("bullet", f"{prefix}{chunk}"))
        else:
            for chunk in textwrap.wrap(line, width=width) or [line]:
                styled.append(("body", chunk))
    return styled


def _build_minimal_pdf(styled_lines: list[tuple[str, str]]) -> bytes:
    """Generate a clean multi-page PDF 1.4 document using pure Python (zero dependencies)."""
    pages: list[list[tuple[str, str]]] = []
    current_page: list[tuple[str, str]] = []
    y = 755
    for kind, text in styled_lines:
        step = 18 if kind == "h1" else 15 if kind in ("h2", "h3") else 10 if kind == "blank" else 13
        if y - step < 48:
            pages.append(current_page)
            current_page = []
            y = 755
        current_page.append((kind, text))
        y -= step
    if current_page or not pages:
        pages.append(current_page)

    def _pdf_escape(s: str) -> str:
        replacements = {
            "\u2013": "-",
            "\u2014": "--",
            "\u2022": "-",
            "\u25cf": "-",
            "\u25aa": "-",
            "\u2018": "'",
            "\u2019": "'",
            "\u201c": '"',
            "\u201d": '"',
            "\u2192": "->",
            "\u2265": ">=",
            "\u2264": "<=",
        }
        for src, dst in replacements.items():
            s = s.replace(src, dst)
        ascii_safe = s.encode("latin-1", errors="replace").decode("latin-1")
        return ascii_safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objects: list[bytes] = []
    # Object 1: Catalog, Object 2: Pages, Object 3: Helvetica, Object 4: Helvetica-Bold
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    page_obj_ids: list[int] = []
    next_id = 5
    page_entries: list[bytes] = []

    for page_lines in pages:
        content_ops = ["BT"]
        cur_y = 755
        for kind, text in page_lines:
            if kind == "blank":
                cur_y -= 9
                continue
            font = "/F2" if kind in ("h1", "h2", "h3") else "/F1"
            size = 16 if kind == "h1" else 11 if kind == "h2" else 10.5 if kind == "h3" else 10
            content_ops.append(f"{font} {size} Tf")
            content_ops.append(f"1 0 0 1 50 {cur_y} Tm")
            content_ops.append(f"({_pdf_escape(text)}) Tj")
            cur_y -= 18 if kind == "h1" else 15 if kind in ("h2", "h3") else 13
        content_ops.append("ET")
        stream_data = "\n".join(content_ops).encode("latin-1")
        content_id = next_id
        page_id = next_id + 1
        next_id += 2
        page_obj_ids.append(page_id)

        page_entries.append(
            f"{content_id} 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("latin-1")
            + stream_data
            + b"\nendstream\nendobj\n"
        )
        page_entries.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >>\nendobj\n".encode("latin-1")
        )

    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_ids)} >>\nendobj\n".encode("latin-1"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    objects.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n")
    objects.extend(page_entries)

    pdf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(pdf)


def export_resume_pdf(markdown_text: str) -> bytes:
    """Export resume Markdown to an ATS-safe PDF."""
    styled = _wrap_markdown_lines(markdown_text)
    try:
        from reportlab.lib.pagesizes import letter  # type: ignore
        from reportlab.pdfgen import canvas  # type: ignore

        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=letter)
        y = 750
        for kind, text in styled:
            if y < 50:
                c.showPage()
                y = 750
            if kind == "blank":
                y -= 8
                continue
            if kind == "h1":
                c.setFont("Helvetica-Bold", 16)
                c.drawString(50, y, text)
                y -= 20
            elif kind == "h2":
                c.setFont("Helvetica-Bold", 11)
                c.drawString(50, y, text)
                y -= 16
            elif kind == "h3":
                c.setFont("Helvetica-Bold", 10.5)
                c.drawString(50, y, text)
                y -= 14
            else:
                c.setFont("Helvetica", 10)
                c.drawString(50, y, text)
                y -= 13
        c.save()
        return buf.getvalue()
    except ImportError:
        return _build_minimal_pdf(styled)


def _build_minimal_docx(styled_lines: list[tuple[str, str]]) -> bytes:
    """Create a valid ATS-friendly OOXML .docx archive using only stdlib zipfile."""
    paras: list[str] = []
    for kind, text in styled_lines:
        if kind == "blank":
            paras.append("<w:p/>")
            continue
        escaped = xml_escape(text)
        if kind in ("h1", "h2", "h3"):
            sz = "32" if kind == "h1" else "24" if kind == "h2" else "22"
            paras.append(
                f'<w:p><w:r><w:rPr><w:b/><w:sz w:val="{sz}"/></w:rPr>'
                f'<w:t xml:space="preserve">{escaped}</w:t></w:r></w:p>'
            )
        else:
            paras.append(
                f'<w:p><w:r><w:rPr><w:sz w:val="20"/></w:rPr>'
                f'<w:t xml:space="preserve">{escaped}</w:t></w:r></w:p>'
            )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(paras)}<w:sectPr/></w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document_xml)
    return buf.getvalue()


def export_resume_docx(markdown_text: str) -> bytes:
    """Export resume Markdown to an ATS-safe DOCX document."""
    styled = _wrap_markdown_lines(markdown_text, width=10000)
    try:
        import docx  # type: ignore

        doc = docx.Document()
        for kind, text in styled:
            if kind == "blank":
                continue
            if kind == "h1":
                doc.add_heading(text, level=0)
            elif kind == "h2":
                doc.add_heading(text, level=1)
            elif kind == "h3":
                doc.add_heading(text, level=2)
            elif kind == "bullet":
                bullet_text = text[2:] if text.startswith("- ") else text
                doc.add_paragraph(bullet_text, style="List Bullet")
            else:
                doc.add_paragraph(text)
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()
    except ImportError:
        return _build_minimal_docx(styled)


def export_resume_html(markdown_text: str) -> str:
    """Render clean print-ready ATS-safe HTML from resume Markdown."""
    blocks: list[str] = []
    in_list = False
    for raw in markdown_text.splitlines():
        line = raw.strip()
        if not line:
            if in_list:
                blocks.append("</ul>")
                in_list = False
            continue
        if line.startswith("# "):
            if in_list:
                blocks.append("</ul>")
                in_list = False
            blocks.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            if in_list:
                blocks.append("</ul>")
                in_list = False
            blocks.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("### "):
            if in_list:
                blocks.append("</ul>")
                in_list = False
            blocks.append(f"<h3>{html.escape(line[4:])}</h3>")
        elif line.startswith(("- ", "* ")):
            if not in_list:
                blocks.append("<ul>")
                in_list = True
            blocks.append(f"<li>{html.escape(line[2:])}</li>")
        else:
            if in_list:
                blocks.append("</ul>")
                in_list = False
            blocks.append(f"<p>{html.escape(line)}</p>")
    if in_list:
        blocks.append("</ul>")

    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<style>body{font-family:Inter,Arial,sans-serif;max-width:820px;margin:32px auto;color:#111;line-height:1.45;}"
        "h1{margin-bottom:4px;font-size:24px;}h2{border-bottom:1px solid #cbd5e1;padding-bottom:4px;margin-top:18px;font-size:14px;text-transform:uppercase;letter-spacing:.05em;}"
        "h3{margin:10px 0 4px;font-size:13px;}ul{margin:4px 0 10px 18px;}li{margin-bottom:3px;font-size:13px;}p{font-size:13px;margin:4px 0;}</style>"
        f"</head><body>{''.join(blocks)}</body></html>"
    )
