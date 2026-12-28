"""Show results as web pages, where Arabic is displayed properly.

The terminal on a Mac shows Arabic with detached letters and in the wrong
order, so it is the wrong place to read the law. A browser shows it properly.
The search and answer commands therefore write their results to a page too.
"""

from __future__ import annotations

import html
import re
import sys
import webbrowser
from pathlib import Path

from markdown_it import MarkdownIt

from egyptian_law_rag.answering import Response
from egyptian_law_rag.retrieval import SearchResult

# How the status of a law reads in Arabic, on the small label next to a result.
_STATUS_AR = {"in_force": "ساري", "repealed": "ملغى", "superseded": "مستبدل"}

# Markdown as the model writes it (lists, bold, tables), turned into HTML. Raw HTML in
# the text is shown as text and never run: "html" is off.
_MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable("table")

# Each block at the top level of a rendered answer starts its own line.
_BLOCK_START = re.compile(r"^<(p|ol|ul|h[1-6]|blockquote|pre|table)>", re.MULTILINE)

# The style of an article card. The pages and the web interface share it, so
# its class names start with "law-" to stay clear of the interface's own styles.
CARD_CSS = """
.law-latin { direction: ltr; unicode-bidi: isolate;
             font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; }
.law-line { color: #57606a; font-size: 0.95rem; }
.law-subheading { margin-top: 1.2rem; font-weight: 600; color: #57606a; font-size: 0.95rem; }
.law-answer { font-size: 1.05rem; line-height: 1.9; }
.law-missing { color: #57606a; }
.law-answer > :first-child { margin-top: 0; }
.law-answer > :last-child { margin-bottom: 0; }
.law-card { background: #fff; border: 1px solid #dedbd4; border-radius: 10px;
            padding: 1rem 1.4rem; margin: 1.2rem 0; direction: rtl; color: #1f2328;
            font-family: "SF Arabic", "Geeza Pro", "Noto Naskh Arabic", Tahoma, sans-serif;
            line-height: 1.9; }
.law-card h2 { font-size: 1.1rem; margin: 0.2rem 0; }
.law-score { float: left; color: #57606a; font-size: 0.9rem; }
.law-badge { display: inline-block; border: 1px solid #c9c6bd; border-radius: 999px;
             padding: 0 0.6rem; font-size: 0.85rem; color: #57606a;
             margin-inline-start: 0.5rem; vertical-align: middle; }
"""

_PAGE = """<!doctype html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: "SF Arabic", "Geeza Pro", "Noto Naskh Arabic", Tahoma, sans-serif;
         max-width: 48rem; margin: 2rem auto; padding: 0 1rem; line-height: 1.9;
         background: #faf9f6; color: #1f2328; }}
  h1 {{ font-size: 1.3rem; margin-bottom: 0; }}
  .section {{ margin-top: 1.8rem; }}
  .answer {{ background: #fff; border: 1px solid #dedbd4; border-radius: 10px;
             padding: 1rem 1.4rem; margin: 1.2rem 0; }}
  details {{ margin-top: 1.5rem; color: #57606a; }}
  pre {{ white-space: pre-wrap; direction: ltr; unicode-bidi: isolate; background: #fff;
         border: 1px solid #dedbd4; border-radius: 8px; padding: 1rem;
         font-size: 0.85rem; line-height: 1.7; color: #1f2328; }}
  footer {{ color: #57606a; font-size: 0.85rem; margin-top: 2rem; }}
{card_css}{css}</style>
</head>
<body>
<h1>{heading}</h1>
{body}
<footer>هذا المشروع تعليمي وليس استشارة قانونية. راجع دائمًا النص في مصدره.<br>
<span class="law-latin">A study project, not legal advice. Check the text at its source.</span>
</footer>
</body>
</html>
"""

_CARD = """<article class="law-card">
<div class="law-score law-latin">#{rank} &middot; similarity {score:.2f}</div>
<h2>{citation_ar}<span class="law-badge">{status}</span></h2>
<div class="law-latin law-line">{citation_en}</div>
<div class="law-line">{chapter}</div>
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
    return page(heading, f'<p class="law-line">{summary}</p>' + cards(results))


def answer_html(answer: str, *, missing: bool = False) -> str:
    """The model's answer as HTML, every top-level block reading in the direction of its text.

    "dir=auto" is what makes an Arabic list put its numbers on the right and an English
    one on the left; CSS alone cannot do that.
    """
    body = _BLOCK_START.sub(r'<\1 dir="auto">', _MARKDOWN.render(answer))
    return f'<div class="law-answer{" law-missing" if missing else ""}">{body}</div>'


def answer_page(question: str, response: Response) -> str:
    """A page with the answer, the articles it relies on, and what the model was given."""
    heading = html.escape(f"السؤال: «{question}»")
    body = (
        f'<div class="answer">{answer_html(response.answer, missing=not response.found)}</div>'
        f'<div class="law-latin law-line">Tokens: {response.prompt_tokens:,} in, '
        f"{response.completion_tokens:,} out. Model: {html.escape(response.model)}</div>"
        '<h2 class="section">المصادر التي اعتمد عليها الجواب</h2>'
        + cards(response.sources)
        + _prompt(response.messages)
    )
    return page(heading, body)


def page(heading: str, body: str, css: str = "") -> str:
    """A whole page, in Arabic and reading from the right, with the shared styles and
    whatever extra styles ``css`` adds for what this page alone shows."""
    return _PAGE.format(title=heading, heading=heading, body=body, card_css=CARD_CSS, css=css)


def cards(results: list[SearchResult]) -> str:
    """The articles as cards, one after the other."""
    return "".join(_card(result) for result in results)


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
