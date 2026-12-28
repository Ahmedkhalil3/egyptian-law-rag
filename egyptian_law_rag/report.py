"""Show results as web pages, where Arabic is displayed properly.

The terminal on a Mac shows Arabic with detached letters and in the wrong
order, so it is the wrong place to read the law. A browser shows it properly.
The search and answer commands therefore write their results to a page too.
"""

from __future__ import annotations

import html
import sys
import webbrowser
from pathlib import Path

from egyptian_law_rag.answering import Response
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
  h2 {{ font-size: 1.1rem; margin: 0.2rem 0; }}
  .section {{ margin-top: 1.8rem; }}
  article, .answer {{ background: #fff; border: 1px solid #dedbd4; border-radius: 10px;
                      padding: 1rem 1.4rem; margin: 1.2rem 0; }}
  .answer {{ font-size: 1.05rem; }}
  .missing {{ color: #57606a; }}
  .answer p:first-child {{ margin-top: 0; }}
  .answer p:last-child {{ margin-bottom: 0; }}
  .line {{ color: #57606a; font-size: 0.95rem; }}
  .score {{ float: left; color: #57606a; font-size: 0.9rem; }}
  .badge {{ display: inline-block; border: 1px solid #c9c6bd; border-radius: 999px;
            padding: 0 0.6rem; font-size: 0.85rem; color: #57606a;
            margin-inline-start: 0.5rem; vertical-align: middle; }}
  details {{ margin-top: 1.5rem; color: #57606a; }}
  pre {{ white-space: pre-wrap; direction: ltr; unicode-bidi: isolate; background: #fff;
         border: 1px solid #dedbd4; border-radius: 8px; padding: 1rem;
         font-size: 0.85rem; line-height: 1.7; color: #1f2328; }}
  footer {{ color: #57606a; font-size: 0.85rem; margin-top: 2rem; }}
</style>
</head>
<body>
<h1>{heading}</h1>
{body}
<footer>هذا المشروع تعليمي وليس استشارة قانونية. راجع دائمًا النص في مصدره.<br>
<span class="latin">A study project, not legal advice. Check the text at its source.</span>
</footer>
</body>
</html>
"""

_CARD = """<article>
<div class="score latin">#{rank} &middot; similarity {score:.2f}</div>
<h2>{citation_ar}<span class="badge">{status}</span></h2>
<div class="latin line">{citation_en}</div>
<div class="line">{chapter}</div>
<p>{text}</p>
<a href="{url}">افتح المادة في مصدرها</a>
</article>"""


def search_page(query: str, results: list[SearchResult]) -> str:
    """A page that lists what a search found."""
    heading = html.escape(f"نتائج البحث عن: «{query}»")
    if results:
        summary = (
            f"{len(results)} نتيجة، من الأقرب إلى الأبعد. التشابه رقم بين 0 و1، "
            "وكلما ارتفع كان النص أقرب إلى السؤال."
        )
    else:
        summary = "لا توجد نتائج. ابنِ الفهرس أولًا بأمر: uv run python -m egyptian_law_rag.index"
    body = f'<p class="line">{summary}</p>' + "".join(_card(result) for result in results)
    return _page(heading, body)


def answer_page(question: str, response: Response) -> str:
    """A page with the answer, the articles it relies on, and what the model was given."""
    heading = html.escape(f"السؤال: «{question}»")
    paragraphs = "".join(
        f"<p>{html.escape(paragraph.strip())}</p>"
        for paragraph in response.answer.split("\n")
        if paragraph.strip()
    )
    body = (
        f'<div class="answer{" missing" if not response.found else ""}">{paragraphs}</div>'
        f'<div class="latin line">Tokens: {response.prompt_tokens:,} in, '
        f"{response.completion_tokens:,} out. Model: {html.escape(response.model)}</div>"
        '<h2 class="section">المصادر التي اعتمد عليها الجواب</h2>'
        + "".join(_card(result) for result in response.sources)
        + _prompt(response.messages)
    )
    return _page(heading, body)


def _page(heading: str, body: str) -> str:
    return _PAGE.format(title=heading, heading=heading, body=body)


def _card(result: SearchResult) -> str:
    chunk = result.chunk
    return _CARD.format(
        rank=result.rank,
        score=result.score,
        citation_ar=html.escape(chunk.citation_ar),
        status=_STATUS_AR.get(chunk.law_status, chunk.law_status),
        citation_en=html.escape(chunk.citation_en),
        chapter=html.escape(chunk.chapter),
        text=html.escape(chunk.text),
        url=html.escape(chunk.url, quote=True),
    )


def _prompt(messages: list[dict]) -> str:
    shown = "".join(f"<pre>{html.escape(message['content'])}</pre>" for message in messages)
    return f"<details><summary>ما أُرسل إلى النموذج بالضبط</summary>{shown}</details>"


def write_page(text: str, path: Path) -> Path:
    """Write a page and return where it was written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def finish_page(page: Path, *, interactive: bool, open_it: bool = True) -> None:
    """Say where the page is, and open it in the browser when a person is waiting."""
    if interactive and open_it:
        open_page(page)
        print(f"\nThe results are on the page just opened in your browser:\n  {page}")
    else:
        print(f"\nOpen this file in a browser to read the Arabic properly:\n  {page}")


def a_person_is_reading() -> bool:
    """True when the command was typed in a terminal, false inside a script."""
    return sys.stdout.isatty()


def open_page(path: Path) -> bool:
    """Show the page in the default browser."""
    return webbrowser.open(path.resolve().as_uri())
