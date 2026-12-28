"""Show the results of a search as a web page.

The terminal on a Mac shows Arabic with detached letters and in the wrong
order, so it is the wrong place to read the law. A browser shows it properly.
The search command therefore writes its results to a page as well.
"""

from __future__ import annotations

import html
import webbrowser
from pathlib import Path

from egyptian_law_rag.config import SEARCH_PAGE
from egyptian_law_rag.retrieval import SearchResult

# How the status of a law reads in Arabic, on the small label next to a result.
_STATUS_AR = {"in_force": "ساري", "repealed": "ملغى", "superseded": "مستبدل"}

_PAGE = """<!doctype html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: "SF Arabic", "Geeza Pro", "Noto Naskh Arabic", Tahoma, sans-serif;
         max-width: 48rem; margin: 2rem auto; padding: 0 1rem; line-height: 1.9;
         background: #faf9f6; color: #1f2328; }}
  .latin {{ direction: ltr; unicode-bidi: isolate;
            font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; }}
  h1 {{ font-size: 1.3rem; margin-bottom: 0; }}
  article {{ background: #fff; border: 1px solid #dedbd4; border-radius: 10px;
             padding: 1rem 1.4rem; margin: 1.2rem 0; }}
  h2 {{ font-size: 1.1rem; margin: 0.2rem 0; }}
  .line {{ color: #57606a; font-size: 0.95rem; }}
  .score {{ float: left; color: #57606a; font-size: 0.9rem; }}
  .badge {{ display: inline-block; border: 1px solid #c9c6bd; border-radius: 999px;
            padding: 0 0.6rem; font-size: 0.85rem; color: #57606a;
            margin-inline-start: 0.5rem; vertical-align: middle; }}
  footer {{ color: #57606a; font-size: 0.85rem; margin-top: 2rem; }}
</style>
</head>
<body>
<h1>{heading}</h1>
<p class="line">{summary}</p>
{results}
<footer>هذا المشروع تعليمي وليس استشارة قانونية. راجع دائمًا النص في مصدره.<br>
<span class="latin">A study project, not legal advice. Check the text at its source.</span>
</footer>
</body>
</html>
"""

_RESULT = """<article>
<div class="score latin">#{rank} &middot; similarity {score:.2f}</div>
<h2>{citation_ar}<span class="badge">{status}</span></h2>
<div class="latin line">{citation_en}</div>
<div class="line">{chapter}</div>
<p>{text}</p>
<a href="{url}">افتح المادة في مصدرها</a>
</article>"""


def render(query: str, results: list[SearchResult]) -> str:
    """The page as one text."""
    heading = html.escape(f"نتائج البحث عن: «{query}»")
    if results:
        summary = (
            f"{len(results)} نتيجة، من الأقرب إلى الأبعد. التشابه رقم بين 0 و1، "
            "وكلما ارتفع كان النص أقرب إلى السؤال."
        )
    else:
        summary = "لا توجد نتائج. ابنِ الفهرس أولًا بأمر: uv run python -m egyptian_law_rag.index"
    cards = [_card(result) for result in results]
    return _PAGE.format(title=heading, heading=heading, summary=summary, results="\n".join(cards))


def _card(result: SearchResult) -> str:
    chunk = result.chunk
    return _RESULT.format(
        rank=result.rank,
        score=result.score,
        citation_ar=html.escape(chunk.citation_ar),
        status=_STATUS_AR.get(chunk.law_status, chunk.law_status),
        citation_en=html.escape(chunk.citation_en),
        chapter=html.escape(chunk.chapter),
        text=html.escape(chunk.text),
        url=html.escape(chunk.url, quote=True),
    )


def write_page(query: str, results: list[SearchResult], path: Path | None = None) -> Path:
    """Write the page and return where it was written."""
    path = path or SEARCH_PAGE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(query, results), encoding="utf-8")
    return path


def open_page(path: Path) -> bool:
    """Show the page in the default browser."""
    return webbrowser.open(path.resolve().as_uri())
