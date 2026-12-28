"""A chunk is one article, ready to be stored, searched and cited.

The unit of retrieval is the article because the article is also the unit of
citation: an answer has to be able to say "Article 113 of Law 14 of 2025".
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from egyptian_law_rag.config import DATASET_FILE

# What the vector store accepts as metadata: single values, no lists.
MetadataValue = str | int


class Chunk(BaseModel):
    id: str = Field(description="law id / part / article number, e.g. 'labour-14-2025/annexed/113'")
    law_id: str
    law_title_ar: str
    law_title_en: str
    law_number: int | None = Field(default=None, description="None for the Constitution")
    law_year: int
    section: str = Field(description="id of the section the law belongs to, e.g. 'work'")
    law_status: str = Field(description="'in_force', 'repealed', 'superseded' or 'amended'")
    part: str = Field(description="'main', 'issuance' or 'annexed'")
    article: int
    chapter: str = Field(default="", description="headings above the article, outermost first")
    text: str = Field(description="the article text")
    url: str = Field(default="", description="where this exact version of the text came from")
    reference: str = Field(default="", description="revision id or file hash of the source")

    @property
    def citation_ar(self) -> str:
        """How the article is cited in Arabic."""
        number = (
            f" رقم {self.law_number} لسنة {self.law_year}" if self.law_number is not None else ""
        )
        issuing = " (قانون الإصدار)" if self.part == "issuance" else ""
        return f"{self.law_title_ar}{number}، المادة {self.article}{issuing}"

    @property
    def citation_en(self) -> str:
        """How the article is cited in English."""
        number = f" No. {self.law_number} of {self.law_year}" if self.law_number is not None else ""
        issuing = " (issuing law)" if self.part == "issuance" else ""
        return f"{self.law_title_en}{number}, Article {self.article}{issuing}"

    def to_embed_text(self) -> str:
        """The text that is turned into a vector.

        The citation and the chapter headings go in front of the article so
        that the vector knows which law and which subject the article belongs
        to, not only which words it contains.
        """
        return "\n".join(part for part in (self.citation_ar, self.chapter, self.text) if part)

    def to_metadata(self) -> dict[str, MetadataValue]:
        """Everything the vector store needs to rebuild this chunk after a search."""
        return {
            "id": self.id,
            "law_id": self.law_id,
            "law_title_ar": self.law_title_ar,
            "law_title_en": self.law_title_en,
            "law_number": self.law_number if self.law_number is not None else 0,
            "law_year": self.law_year,
            "section": self.section,
            "law_status": self.law_status,
            "part": self.part,
            "article": self.article,
            "chapter": self.chapter,
            "url": self.url,
            "reference": self.reference,
        }

    @classmethod
    def from_metadata(cls, metadata: dict[str, MetadataValue], text: str) -> Chunk:
        fields = dict(metadata)
        number = fields.pop("law_number")
        return cls.model_validate({**fields, "law_number": int(number) or None, "text": text})

    @classmethod
    def from_record(cls, record: dict) -> Chunk:
        """Build a chunk from one line of ``data/processed/articles.jsonl``."""
        source = record.get("source", {})
        return cls(
            id=record["id"],
            law_id=record["law_id"],
            law_title_ar=record["law_title_ar"],
            law_title_en=record["law_title_en"],
            law_number=record.get("law_number"),
            law_year=record["law_year"],
            section=record["section"],
            law_status=record["law_status"],
            part=record["part"],
            article=record["article"],
            chapter=" > ".join(record.get("context", [])),
            text=record["text"],
            url=source.get("url", ""),
            reference=source.get("reference", ""),
        )


def load_chunks(path: Path = DATASET_FILE) -> list[Chunk]:
    """Read every article of the dataset."""
    with path.open(encoding="utf-8") as f:
        return [Chunk.from_record(json.loads(line)) for line in f if line.strip()]
