"""The law registry: which laws are covered, how they are grouped, where their text comes from.

The registry lives in ``laws.toml`` so that a law can be added without
touching any code. Loading it validates the file and checks that its parts
refer to each other consistently.
"""

from __future__ import annotations

import tomllib
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
REGISTRY_FILE = ROOT / "laws.toml"


class Section(BaseModel):
    """A group of laws the user can choose from in the interface."""

    id: str
    title_ar: str
    title_en: str


class Law(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9-]+$")
    title_ar: str
    title_en: str
    number: int | None = Field(
        default=None, description="the law's number; None for the Constitution"
    )
    year: int
    section: str
    # "amended": the law is in force, but this text is its version before later amendments.
    status: Literal["in_force", "repealed", "superseded", "amended"]
    effective_from: date | None = None
    effective_to: date | None = None
    repeals: list[str] = Field(default_factory=list, description="ids of laws this law repealed")
    repealed_by: str | None = None
    source: Literal["wikisource", "pdf"] = Field(
        default="wikisource",
        description="'pdf' for an official PDF, 'wikisource' for a volunteer transcription",
    )
    wikisource: str | None = Field(
        default=None, description="exact title of the Wikisource page holding the text"
    )
    pdf_url: str | None = Field(
        default=None, description="URL of the official PDF holding the text"
    )
    stop_at: str = Field(
        default="", description="regex; parsing stops at a heading that matches it"
    )
    article_count: int | None = Field(
        default=None,
        description="articles the official text has, if known; checked against what was parsed",
    )
    official_url: str = Field(default="", description="official PDF of the text, if one is known")
    note: str = Field(
        default="", description="known gaps in the text and how dates were established"
    )


class Registry(BaseModel):
    sections: list[Section]
    laws: list[Law]

    def check(self) -> list[str]:
        """Return problems found in the registry, as readable sentences."""
        problems = []
        section_ids = [section.id for section in self.sections]
        law_ids = [law.id for law in self.laws]

        for label, ids in (("section", section_ids), ("law", law_ids)):
            repeated = sorted({item for item in ids if ids.count(item) > 1})
            if repeated:
                problems.append(f"duplicate {label} ids: {', '.join(repeated)}")

        for law in self.laws:
            if law.section not in section_ids:
                problems.append(f"{law.id}: unknown section {law.section!r}")
            for target in [*law.repeals, *([law.repealed_by] if law.repealed_by else [])]:
                if target not in law_ids:
                    problems.append(f"{law.id}: refers to {target!r}, which is not in the registry")
            if law.status == "repealed" and not (law.repealed_by or law.effective_to):
                problems.append(
                    f"{law.id}: repealed but neither repealed_by nor effective_to is set"
                )
            if law.source == "wikisource" and not law.wikisource:
                problems.append(f"{law.id}: source is wikisource but no wikisource title is set")
            if law.source == "pdf" and not law.pdf_url:
                problems.append(f"{law.id}: source is pdf but pdf_url is not set")
        return problems


def load_registry(path: Path = REGISTRY_FILE) -> Registry:
    """Load and validate ``laws.toml``."""
    with path.open("rb") as f:
        data = tomllib.load(f)
    registry = Registry.model_validate(data)
    problems = registry.check()
    if problems:
        raise ValueError("problems in laws.toml:\n  " + "\n  ".join(problems))
    return registry
