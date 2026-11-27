"""Multi-format resume document extractor with pure-Python fallbacks."""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path


SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx"}


def _clean_extracted_text(text: str) -> str:
    """Normalize whitespace and bullet glyphs without collapsing section structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2022", "- ").replace("\u25cf", "- ").replace("\u25aa", "- ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_docx_fallback(data: bytes) -> str:
    """Read paragraphs from a .docx OOXML archive using only stdlib zipfile + XML."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if "word/document.xml" not in archive.namelist():
            raise ValueError("Invalid DOCX file: missing word/document.xml")
        xml_bytes = archive.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p"):
            parts: list[str] = []
            is_bullet = False
            for node in elem.iter():
                if node.tag.endswith("}numPr"):
                    is_bullet = True
                elif node.tag.endswith("}t") and node.text:
                    parts.append(node.text)
                elif node.tag.endswith("}tab"):
                    parts.append(" | ")
                elif node.tag.endswith("}br"):
                    parts.append("\n")
            line = "".join(parts).strip()
            if line:
                if is_bullet and not line.startswith(("- ", "* ", "• ", "▪ ")):
                    line = f"- {line}"
                paragraphs.append(line)
    return "\n".join(paragraphs)


def _extract_docx(data: bytes) -> str:
    try:
        import docx  # type: ignore

        doc = docx.Document(io.BytesIO(data))
        lines: list[str] = []
        for para in doc.paragraphs:
            txt = para.text.strip()
            if txt:
                style_name = (para.style.name or "").lower() if para.style else ""
                if ("bullet" in style_name or "list" in style_name) and not txt.startswith(("- ", "* ", "• ", "▪ ")):
                    txt = f"- {txt}"
                lines.append(txt)
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    lines.append(row_text)
        return _clean_extracted_text("\n".join(lines))
    except ImportError:
        return _clean_extracted_text(_extract_docx_fallback(data))


def _decode_pdf_literal(raw: bytes) -> str:
    """Decode PDF literal string escapes into readable text."""
    out: list[str] = []
    i = 0
    n = len(raw)
    escapes = {ord("n"): "\n", ord("r"): "\r", ord("t"): "\t", ord("b"): "\b", ord("f"): "\f", ord("("): "(", ord(")"): ")", ord("\\"): "\\"}
    while i < n:
        ch = raw[i]
        if ch == 92 and i + 1 < n:  # backslash
            nxt = raw[i + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
                continue
            if nxt in (10, 13):  # line continuation
                i += 3 if nxt == 13 and i + 2 < n and raw[i + 2] == 10 else 2
                continue
            if 48 <= nxt <= 55:  # octal \ddd
                oct_digits = []
                j = i + 1
                while j < n and len(oct_digits) < 3 and 48 <= raw[j] <= 55:
                    oct_digits.append(chr(raw[j]))
                    j += 1
                code = int("".join(oct_digits), 8)
                out.append(chr(code) if 32 <= code < 256 else " ")
                i = j
                continue
            out.append(chr(nxt) if 32 <= nxt < 127 else " ")
            i += 2
            continue
        out.append(chr(ch) if 32 <= ch < 256 or ch in (9, 10, 13) else " ")
        i += 1
    return "".join(out)


def _read_pdf_literal(stream: bytes, pos: int) -> tuple[str, int]:
    """Read a balanced PDF literal string starting at '(' and return (decoded_text, next_pos)."""
    depth = 1
    i = pos + 1
    n = len(stream)
    buf = bytearray()
    while i < n and depth > 0:
        ch = stream[i]
        if ch == 92 and i + 1 < n:  # backslash escape
            buf.append(ch)
            buf.append(stream[i + 1])
            i += 2
            continue
        if ch == 40:  # '('
            depth += 1
            buf.append(ch)
        elif ch == 41:  # ')'
            depth -= 1
            if depth > 0:
                buf.append(ch)
        else:
            buf.append(ch)
        i += 1
    return _decode_pdf_literal(bytes(buf)), i


def _extract_lines_from_pdf_stream(decompressed: bytes) -> list[str]:
    """Parse PDF text positioning and showing operators to preserve line breaks."""
    lines: list[str] = []
    cur_parts: list[str] = []
    stack: list[tuple[str, object]] = []
    last_y: float | None = None

    def flush_line() -> None:
        nonlocal cur_parts
        line = "".join(cur_parts).strip()
        if line:
            lines.append(line)
        cur_parts = []

    def append_piece(piece: str) -> None:
        if not piece:
            return
        if cur_parts and not cur_parts[-1].endswith((" ", "\t")) and not piece.startswith((" ", "\t")):
            cur_parts.append(" ")
        cur_parts.append(piece)

    i = 0
    n = len(decompressed)
    while i < n:
        ch = decompressed[i]
        if ch in (9, 10, 12, 13, 32):
            i += 1
            continue
        if ch == 37:  # '%' comment
            nl = decompressed.find(b"\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if ch == 40:  # '('
            text, i = _read_pdf_literal(decompressed, i)
            stack.append(("str", text))
            continue
        if ch == 91:  # '[' array for TJ
            i += 1
            arr: list[tuple[str, object]] = []
            while i < n and decompressed[i] != 93:
                c = decompressed[i]
                if c in (9, 10, 12, 13, 32):
                    i += 1
                elif c == 40:
                    s, i = _read_pdf_literal(decompressed, i)
                    arr.append(("str", s))
                else:
                    m = re.match(rb"[+\-]?\d+(?:\.\d+)?", decompressed[i:])
                    if m:
                        arr.append(("num", float(m.group(0))))
                        i += len(m.group(0))
                    else:
                        i += 1
            if i < n and decompressed[i] == 93:
                i += 1
            stack.append(("arr", arr))
            continue

        m = re.match(rb"[^\s()\[\]<>{}/%]+", decompressed[i:])
        if not m:
            i += 1
            continue
        tok = m.group(0)
        i += len(tok)

        if re.fullmatch(rb"[+\-]?\d+(?:\.\d+)?", tok):
            stack.append(("num", float(tok)))
            continue

        if tok in (b"Td", b"TD"):
            if len(stack) >= 2 and stack[-1][0] == "num":
                ty = float(stack[-1][1])  # type: ignore[arg-type]
                if abs(ty) > 1.0:
                    flush_line()
            stack.clear()
        elif tok == b"Tm":
            if len(stack) >= 6 and stack[-1][0] == "num":
                y = float(stack[-1][1])  # type: ignore[arg-type]
                if last_y is not None and abs(y - last_y) > 1.0:
                    flush_line()
                last_y = y
            stack.clear()
        elif tok in (b"T*", b"'", b'"'):
            flush_line()
            if tok in (b"'", b'"') and stack and stack[-1][0] == "str":
                append_piece(str(stack[-1][1]))
            stack.clear()
        elif tok == b"Tj":
            if stack and stack[-1][0] == "str":
                append_piece(str(stack[-1][1]))
            stack.clear()
        elif tok == b"TJ":
            if stack and stack[-1][0] == "arr":
                pieces: list[str] = []
                for kind, val in stack[-1][1]:  # type: ignore[attr-defined]
                    if kind == "str":
                        pieces.append(str(val))
                    elif kind == "num" and float(val) < -100.0:  # type: ignore[arg-type]
                        if pieces and not pieces[-1].endswith(" "):
                            pieces.append(" ")
                append_piece("".join(pieces))
            stack.clear()
        elif tok == b"ET":
            flush_line()
            last_y = None
            stack.clear()
        else:
            stack.clear()

    flush_line()
    return lines


def _extract_pdf_fallback(data: bytes) -> str:
    """Best-effort pure-Python PDF text extraction for uncompressed or FlateDecode streams."""
    lines: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\n?endstream", data, flags=re.DOTALL):
        stream_bytes = match.group(1)
        decompressed = stream_bytes
        for candidate in (stream_bytes, stream_bytes.rstrip(b"\r\n")):
            try:
                decompressed = zlib.decompress(candidate)
                break
            except zlib.error:
                continue
        lines.extend(_extract_lines_from_pdf_stream(decompressed))

    text = "\n".join(lines)
    if not text.strip():
        # Fallback for plain ASCII fragments inside simple PDFs
        ascii_runs = re.findall(rb"[A-Za-z0-9@.,:;+\-/()% ]{4,}", data)
        text = "\n".join(run.decode("latin-1", errors="ignore") for run in ascii_runs[:300])
    return _clean_extracted_text(text)


def _extract_pdf(data: bytes) -> str:
    try:
        import pypdf  # type: ignore

        reader = pypdf.PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        return _clean_extracted_text("\n\n".join(pages))
    except ImportError:
        return _extract_pdf_fallback(data)


def extract_text_from_bytes(data: bytes, filename: str = "resume.txt") -> tuple[str, str]:
    """Extract clean text and normalized file format from raw file bytes."""
    ext = Path(filename).suffix.lower() or ".txt"
    fmt = ext.lstrip(".")
    if ext in {".txt", ".md", ".markdown"}:
        return _clean_extracted_text(data.decode("utf-8", errors="replace")), fmt
    if ext == ".docx":
        return _extract_docx(data), "docx"
    if ext == ".pdf":
        return _extract_pdf(data), "pdf"
    # Attempt UTF-8 decode for unknown text-like uploads
    return _clean_extracted_text(data.decode("utf-8", errors="replace")), fmt


def extract_text_from_file(path: str | Path) -> tuple[str, str]:
    """Extract clean text and file format from a local file path."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Resume file not found: {file_path}")
    return extract_text_from_bytes(file_path.read_bytes(), filename=file_path.name)
