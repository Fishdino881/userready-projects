"""REST API for the metadata extractor.

    uvicorn app:app --port 8000
    curl -F "file=@data/test/95980236-Rental-Agreement.png" "http://localhost:8000/extract?method=llm"
"""
from __future__ import annotations

import functools
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from predict import build_extractor
from src.loaders import IMAGE_EXTS, load_text

app = FastAPI(title="Rental agreement metadata extractor", version="1.0")
SUPPORTED = {".docx", *IMAGE_EXTS}


@functools.lru_cache(maxsize=2)
def get_extractor(method: str):
    return build_extractor(method)  # models are loaded once, on first use


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract")
async def extract(file: UploadFile = File(...), method: str = Query("llm", pattern="^(llm|qa)$")):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(415, f"Unsupported file type '{suffix}'. Upload one of: {sorted(SUPPORTED)}")

    # delete=False + manual cleanup: on Windows an open NamedTemporaryFile cannot be reopened by name.
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        tmp.write(await file.read())
        tmp.close()
        text = load_text(tmp.name)
    finally:
        tmp.close()
        Path(tmp.name).unlink(missing_ok=True)

    if not text.strip():
        raise HTTPException(422, "No text could be read from the document.")
    return {"file": file.filename, "method": method, "fields": get_extractor(method).extract(text)}
