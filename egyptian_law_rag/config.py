"""Project settings.

Values that differ from one machine to the next, above all the OpenAI key,
live in the ``.env`` file (copy ``.env.example`` to create it). Everything
else has its default here.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATASET_FILE = DATA_DIR / "processed" / "articles.jsonl"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
VECTOR_DB_DIR = DATA_DIR / "vector_db"
# Where the commands write their results as pages that show Arabic properly.
SEARCH_PAGE = DATA_DIR / "last_search.html"
ANSWER_PAGE = DATA_DIR / "last_answer.html"
# The conversations of the chat interface, one file each.
CONVERSATIONS_DIR = DATA_DIR / "conversations"
# Where the React front end is built to; the server shows the interface from there.
FRONTEND_DIST = ROOT / "frontend" / "dist"


class MissingApiKeyError(RuntimeError):
    """No OpenAI key was found in the environment or in the ``.env`` file."""


class Settings(BaseSettings):
    """Read from environment variables, with the project's ``.env`` as a fallback."""

    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # repr=False keeps the key out of logs whenever a Settings object is printed.
    openai_api_key: str = Field(default="", repr=False)
    chat_model: str = "gpt-6-luna"
    # The model that grades answers. Empty means the chat model. A model is lenient towards
    # its own answers, so a different one judges better; either way its grades are compared
    # with labels made by hand before they are trusted.
    judge_model: str = ""
    embedding_model: str = "text-embedding-3-large"
    # Fewer dimensions make vectors cheaper to store; None keeps the model's full size.
    embedding_dimensions: int | None = None
    # How many articles are fetched for a question. Twelve: measured on the tuning
    # questions, eight missed the right article in 7% of them and twelve in 5%.
    retrieval_k: int = 12


@cache
def get_settings() -> Settings:
    """Read the settings once per run."""
    return Settings()
