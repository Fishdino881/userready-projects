"""Turn an input document (.docx or scanned image) into plain text."""
from __future__ import annotations

import functools
import os
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _docx_text(path: Path) -> str:
    import docx

    doc = docx.Document(str(path))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(p for p in parts if p.strip())


@functools.lru_cache(maxsize=1)
def _easyocr_reader():
    import easyocr

    return easyocr.Reader(["en"], gpu=False, verbose=False)


def _ocr_engine() -> str:
    """Apple Vision (via ocrmac) when available on macOS, otherwise EasyOCR.

    Set the environment variable OCR_ENGINE=easyocr to force EasyOCR on a Mac.
    """
    if os.environ.get("OCR_ENGINE", "").lower() == "easyocr":
        return "easyocr"
    try:
        import ocrmac  # noqa: F401

        return "vision"
    except ImportError:
        return "easyocr"


def _image_text(path: Path) -> str:
    from PIL import Image

    # Upscaling 2x noticeably helps both engines on these low-resolution scans
    # (without it Vision skips short lines such as a party's name).
    image = Image.open(path).convert("RGB")
    image = image.resize((image.width * 2, image.height * 2), Image.LANCZOS)

    if _ocr_engine() == "vision":
        from ocrmac import ocrmac

        lines = ocrmac.OCR(image, recognition_level="accurate").recognize()
        return "\n".join(text for text, _conf, _box in lines)

    import numpy as np

    blocks = _easyocr_reader().readtext(np.array(image), detail=0, paragraph=True)
    return "\n".join(blocks)


def load_text(path: str | Path) -> str:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".docx":
        return _docx_text(path)
    if ext in IMAGE_EXTS:
        return _image_text(path)
    raise ValueError(f"Unsupported file type: {ext}")


def find_document(folder: str | Path, stem: str) -> Path:
    """Locate the file for a CSV 'File Name' (which omits the extension)."""
    folder = Path(folder)
    for candidate in folder.iterdir():
        name = candidate.name
        if name.startswith(stem) and (name[len(stem):].lower() in {".docx", ".pdf.docx"} | IMAGE_EXTS):
            return candidate
    raise FileNotFoundError(f"No document for '{stem}' in {folder}")
