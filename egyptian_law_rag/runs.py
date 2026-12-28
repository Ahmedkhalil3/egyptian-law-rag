"""A run of the test set: what the system answered for every question, kept on disk.

A run costs model calls, so nothing of it is thrown away. The file of a run holds
one line per question from the moment the run starts, and it is written again
after every question, so that stopping the run loses nothing that was finished.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from egyptian_law_rag.config import DATA_DIR

RUNS_DIR = DATA_DIR / "evaluation" / "runs"


class Record(BaseModel):
    """One question of a run: what was asked, and what the system did."""

    # The question, as it was asked.
    id: str
    base: str
    language: str
    category: str
    question: str = Field(min_length=1)
    gold: list[str] = Field(default_factory=list)
    forbidden_laws: list[str] = Field(default_factory=list)
    expected: str = ""

    # What the system did.
    retrieved: list[str] = Field(default_factory=list)  # article ids, best first
    scores: list[float] = Field(default_factory=list)  # the similarity of each retrieved article
    found: bool | None = None  # None when the question was not answered
    answer: str = ""
    cited: list[str] = Field(
        default_factory=list
    )  # article ids, in the order the answer cited them
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0

    # Why there is no result, when there is none.
    pending: bool = True  # the run has not reached this question yet
    error: str = ""  # what went wrong when it was tried

    # What the judge said of the answer, when it was asked.
    grade: str = ""  # "right", "partly" or "wrong"; empty when the answer was not graded
    because: str = ""  # the judge's reason, in English
    judge_model: str = ""
    judge_error: str = ""  # why the answer could not be graded, when it could not

    @property
    def searched(self) -> bool:
        """The search ran for this question, without an error."""
        return not self.pending and not self.error

    @property
    def answered(self) -> bool:
        """The model answered this question."""
        return self.searched and self.found is not None


def load_run(path: Path) -> list[Record]:
    """Read a run. A line that is not a record stops everything, with its number."""
    records: list[Record] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(Record.model_validate_json(line))
        except ValidationError as error:
            raise ValueError(
                f"{path.name}, line {number}, is not a record of a run:\n{error}"
            ) from None
    return records


def save_run(path: Path, records: list[Record]) -> Path:
    """Write the whole run, in a way that cannot leave it half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        "".join(f"{record.model_dump_json()}\n" for record in records), encoding="utf-8"
    )
    os.replace(temporary, path)
    return path
