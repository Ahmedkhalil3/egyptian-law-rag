"""Fetch law pages from Arabic Wikisource and cache them locally.

Each page is stored as JSON under ``data/raw/wikisource/<law id>.json``
together with the Wikisource revision id. The revision id pins the exact
version of the text that was used, so the dataset can be reproduced.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import requests
from pydantic import BaseModel

API_URL = "https://ar.wikisource.org/w/api.php"

# Wikimedia asks automated clients to identify themselves and give a contact.
USER_AGENT = (
    "egyptian-law-rag/0.1 (educational RAG project over Egyptian legislation; "
    "https://github.com/your-username/egyptian-law-rag)"
)
TIMEOUT_SECONDS = 60


class RawPage(BaseModel):
    title: str
    revid: int
    wikitext: str
    fetched_at: str


class FetchError(RuntimeError):
    """The Wikisource API could not return the page."""


def fetch_wikitext(title: str, cache_file: Path, refresh: bool = False) -> RawPage:
    """Return the wikitext of the page ``title``, downloading it unless it is cached."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if cache_file.exists() and not refresh:
        return RawPage.model_validate_json(cache_file.read_text(encoding="utf-8"))

    response = requests.get(
        API_URL,
        params={
            "action": "parse",
            "page": title,
            "prop": "wikitext|revid",
            "redirects": 1,
            "format": "json",
            "formatversion": 2,
        },
        headers={"User-Agent": USER_AGENT},
        timeout=TIMEOUT_SECONDS,
    )
    if response.status_code != 200:
        raise FetchError(f"HTTP {response.status_code} for Wikisource page {title!r}")

    data = response.json()
    if "error" in data:
        code, info = data["error"].get("code"), data["error"].get("info")
        raise FetchError(f"Wikisource returned error {code} for page {title!r}: {info}")

    page = data["parse"]
    raw = RawPage(
        title=page["title"],
        revid=page["revid"],
        wikitext=page["wikitext"],
        fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    cache_file.write_text(raw.model_dump_json(), encoding="utf-8")
    return raw
