"""Reads the text of an uploaded letter."""

from typing import BinaryIO

from pypdf import PdfReader


def pdf_text(file: BinaryIO) -> str:
    """Scanned letters have no text layer and come back empty; the UI then asks for pasted text."""
    reader = PdfReader(file)
    return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
