"""Bring a law's text to disk: download it once, cache it, and read it.

Two kinds of source are supported. A Wikisource page gives wikitext; an
official PDF gives plain text once it has been extracted. Whatever the source,
what comes back pins the exact version that was used, so the dataset can be
reproduced and an answer can be traced to its origin.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import requests
from pydantic import BaseModel, Field

from egyptian_law_rag.pdftext import pdf_to_text
from egyptian_law_rag.registry import Law
from egyptian_law_rag.wikisource import TIMEOUT_SECONDS, USER_AGENT, fetch_wikitext


class SourceText(BaseModel):
    provider: str
    title: str
    text: str
    url: str
    reference: str = Field(
        description="what pins this version of the text: a Wikisource revision or a file hash"
    )
    pages: int | None = None
    removed_lines: list[str] = Field(
        default_factory=list, description="running headers and footers dropped from a PDF"
    )
    rejoined_letters: int = 0


class FetchError(RuntimeError):
    """The file could not be downloaded."""


def load_text(law: Law, raw_dir: Path, refresh: bool = False) -> SourceText:
    """Return the text of ``law`` from its source, downloading it unless cached."""
    if law.source == "pdf":
        pdf_bytes = download(law.pdf_url or "", raw_dir / "pdf" / f"{law.id}.pdf", refresh)
        pdf = pdf_to_text(pdf_bytes)
        return SourceText(
            provider="pdf",
            title=law.title_ar,
            text=pdf.text,
            url=law.pdf_url or "",
            reference=f"sha256 {hashlib.sha256(pdf_bytes).hexdigest()}",
            pages=pdf.pages,
            removed_lines=pdf.removed_lines,
            rejoined_letters=pdf.rejoined_letters,
        )

    page = fetch_wikitext(law.wikisource or "", raw_dir / "wikisource" / f"{law.id}.json", refresh)
    return SourceText(
        provider="wikisource",
        title=page.title,
        text=page.wikitext,
        url=f"https://ar.wikisource.org/w/index.php?oldid={page.revid}",
        reference=f"revid {page.revid}",
    )


def download(url: str, cache_file: Path, refresh: bool = False) -> bytes:
    """Return the bytes at ``url``, keeping a copy at ``cache_file``."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if cache_file.exists() and not refresh:
        return cache_file.read_bytes()

    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_SECONDS)
    if response.status_code != 200:
        raise FetchError(f"HTTP {response.status_code} for {url}")
    if not response.content.startswith(b"%PDF"):
        raise FetchError(f"{url} did not return a PDF (got {response.headers.get('Content-Type')})")
    cache_file.write_bytes(response.content)
    return response.content
