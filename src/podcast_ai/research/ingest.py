"""Document ingestion — reads source materials into text."""

import logging
from pathlib import Path

from podcast_ai.models.research import SourceMaterial, SourceType

logger = logging.getLogger(__name__)


def ingest_source(source: SourceMaterial) -> str:
    """Read a source material and return its text content.

    Supports: plain text files, PDFs (via pdfplumber if installed), URLs (plain fetch).
    Returns the full text content of the source.

    Raises:
        FileNotFoundError: If the source file doesn't exist.
        ValueError: If the source type is not yet supported.
    """
    if source.source_type == SourceType.TEXT:
        return _read_text_file(source.path_or_url)
    elif source.source_type in (SourceType.BOOK, SourceType.PDF, SourceType.PAPER):
        return _read_pdf(source.path_or_url)
    elif source.source_type == SourceType.URL:
        return _fetch_url(source.path_or_url)
    else:
        raise ValueError(f"Unsupported source type: {source.source_type}")


def _read_text_file(path: str) -> str:
    """Read a plain text file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Source file not found: {path}")
    return file_path.read_text(encoding="utf-8")


def _read_pdf(path: str) -> str:
    """Read a PDF file. Requires pdfplumber."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Source file not found: {path}")

    try:
        import pdfplumber
    except ImportError as e:
        raise ImportError(
            "pdfplumber is required for PDF ingestion. Install with: uv add pdfplumber"
        ) from e

    pages = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
    return "\n\n".join(pages)


def _fetch_url(url: str) -> str:
    """Fetch text content from a URL."""
    try:
        import httpx
    except ImportError as e:
        raise ImportError(
            "httpx is required for URL fetching. Install with: uv add httpx"
        ) from e

    response = httpx.get(url, follow_redirects=True, timeout=30.0)
    response.raise_for_status()
    return response.text
