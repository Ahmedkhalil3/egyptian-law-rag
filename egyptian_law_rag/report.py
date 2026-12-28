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

from egyptian_law_rag import scoring
from egyptian_law_rag.answering import Response
from egyptian_law_rag.chunks import Chunk
from egyptian_law_rag.retrieval import SearchResult
from egyptian_law_rag.runs import Record

# How the status of a law reads in Arabic, on the small label next to a result.
_STATUS_AR = {"in_force": "ساري", "repealed": "ملغى", "superseded": "مستبدل", "amended": "معدَّل"}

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
.law-card details { margin-top: 0.6rem; }
.law-card summary { cursor: pointer; }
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
            f"{len(results)} نتيجة، من الأقرب معنًى إلى الأبعد، وفي المكان الأخير قد يأتي "
            "ما تطابقت كلماته مع السؤال. التشابه رقم بين 0 و1، وكلما ارتفع كان النص أقرب "
            "إلى السؤال."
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


# An article, closed until it is asked for.
_ARTICLE = """<details><summary class="law-latin">{heading}{marks}</summary>
<div>{citation_ar}</div>
<p>{text}</p>
<a href="{url}">افتح المادة في مصدرها</a></details>"""


def article_details(chunk: Chunk | None, heading: str, marks: str = "") -> str:
    """An article, closed: ``heading`` is what shows, and its citation and text wait to be
    opened. ``marks`` is HTML put after the heading, built by the caller from its own labels.
    Without the article itself, only the heading and the marks show."""
    if chunk is None:
        return (
            f'<details><summary class="law-latin">{html.escape(heading)}{marks}</summary></details>'
        )
    return _ARTICLE.format(
        heading=html.escape(heading),
        marks=marks,
        citation_ar=html.escape(chunk.citation_ar),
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


# ------------------------------------------------------------ the page of a run

# What the page of a run shows that no other page does: the checks a question passed or
# failed, as small labels, and the tables of its scores.
_RUN_CSS = """
.law-check { display: inline-block; border: 1px solid #c9c6bd; border-radius: 999px;
             padding: 0 0.6rem; margin: 0.15rem 0; margin-inline-end: 0.4rem; font-size: 0.85rem;
             color: #57606a; direction: ltr; unicode-bidi: isolate; }
.law-check.good { color: #15803d; border-color: #15803d; }
.law-check.bad { color: #b42318; border-color: #b42318; }
.law-table { border-collapse: collapse; font-size: 0.88rem; direction: ltr;
             margin: 0.6rem 0 1.2rem; }
.law-table th, .law-table td { padding: 0.15rem 0.7rem; border-bottom: 1px solid #dedbd4;
                               text-align: start; white-space: nowrap; }
.law-table th { color: #57606a; font-weight: 600; }
.law-scroll { overflow-x: auto; }
.law-verdict { margin-top: 0.6rem; }
.law-label { margin-top: 0.5rem; direction: ltr; }
.law-label button, .law-labels button { font: inherit; font-size: 0.85rem; cursor: pointer;
             border-radius: 999px; }
.law-label button { padding: 0.05rem 0.75rem; margin-inline-end: 0.3rem; border: 1px solid #c9c6bd;
                    background: #fff; color: #57606a; }
.law-label button.chosen { background: #0f766e; border-color: #0f766e; color: #fff; }
.law-labels { position: sticky; top: 0; z-index: 5; display: flex; flex-wrap: wrap;
              gap: 0.4rem 1rem;
              align-items: center; direction: ltr; background: #fff; border: 1px solid #dedbd4;
              border-radius: 10px; padding: 0.7rem 1.2rem; margin: 0 0 1rem; font-size: 0.92rem; }
.law-labels button { padding: 0.2rem 0.9rem; background: #0f766e; border: 1px solid #0f766e;
                     color: #fff; }
"""

_RUN_CARD = """<article class="law-card">
<div class="law-latin law-line">#{number} &middot; {category} &middot; {language}
 &middot; {id}</div>
<p class="law-question" dir="{direction}">{question}</p>
<div>{checks}</div>
{answer}
{expected}
{verdict}
{label}
<div class="law-line law-latin">What the search found, best first:</div>
{hits}
<div class="law-latin law-line">{cost}</div>
</article>"""

_NO_ANSWER = "A correct answer says that the law does not cover this, and cites nothing."
_SEARCH_ONLY = (
    '<p class="law-line law-latin">This run only searched: the model was not asked to answer.</p>'
)
_GRADE = """<div class="law-label" data-id="{id}">
<span class="law-line law-latin">Your grade:</span>
<button type="button" data-grade="right">right</button>
<button type="button" data-grade="partly">partly</button>
<button type="button" data-grade="wrong">wrong</button>
</div>"""

# The judge is trusted only as far as it agrees with grades made by hand. The page takes
# those grades: they stay in the browser, and one button saves them as a file for --check.
# The bar stays in view while the page is read.
_LABELS = """<div class="law-labels" id="labels">
<strong>Grades made by hand.</strong>
<span>Grade each answer you read. The judge is trusted only as far as it agrees with them.</span>
<span id="label-count"></span>
<button type="button" id="label-download">Download labels.jsonl</button>
</div>"""

# What takes the grades. It comes last on the page: it has to run after the cards exist.
_LABELS_SCRIPT = """<script>
(function () {
  var key = "egyptian-law-rag:labels", labels = {};
  try { labels = JSON.parse(localStorage.getItem(key) || "{}"); } catch (error) {}
  function keep() { try { localStorage.setItem(key, JSON.stringify(labels)); } catch (error) {} }
  function refresh() {
    document.querySelectorAll(".law-label").forEach(function (box) {
      box.querySelectorAll("button").forEach(function (button) {
        button.classList.toggle("chosen", labels[box.dataset.id] === button.dataset.grade);
      });
    });
    document.getElementById("label-count").textContent = Object.keys(labels).length + " labelled";
  }
  document.querySelectorAll(".law-label button").forEach(function (button) {
    button.addEventListener("click", function () {
      labels[button.parentNode.dataset.id] = button.dataset.grade;
      keep();
      refresh();
    });
  });
  document.getElementById("label-download").addEventListener("click", function () {
    var lines = Object.keys(labels).sort().map(function (id) {
      return JSON.stringify({ id: id, grade: labels[id] });
    });
    var link = document.createElement("a");
    link.href = URL.createObjectURL(
      new Blob(["\\n".join(lines) + "\\n"], { type: "application/x-ndjson" }));
    link.download = "labels.jsonl";
    document.body.appendChild(link);
    link.click();
    link.remove();
  });
  refresh();
})();
</script>"""


def evaluation_page(
    records: list[Record], status: dict[str, str], chunks: dict[str, Chunk], name: str
) -> str:
    """The page of a run: its scores, then every question with the answer, what a correct
    answer has to say and what the search found. Questions with a failed check come first.

    ``status`` says for every article whether its law is in force, and ``chunks`` holds the
    articles by id; both come from the dataset. ``name`` is the name of the run.
    """
    # The name of the run stands in this English line, not in the Arabic title: there the
    # text direction would reverse its parts.
    intro = (
        f'<p class="law-latin law-line">Run {html.escape(name)}. {len(records)} questions: '
        f"{scoring.outcome(records)}. Questions with a failed check come first.</p>"
    )
    tables = "".join(
        f'<h2 class="section law-latin">{title}</h2>'
        + table_html(scoring.table(records, status, group))
        for group, title in (("language", "By language"), ("category", "By kind"))
    )
    if any(record.answered for record in records):
        intro += _LABELS
    scored = [(record, scoring.score(record, status)) for record in records]
    wrong = [pair for pair in scored if _went_wrong(pair)]
    rest = [pair for pair in scored if not _went_wrong(pair)]
    cards = "".join(
        _run_card(number, record, scores, status, chunks)
        for number, (record, scores) in enumerate(wrong + rest, start=1)
    )
    taking_grades = _LABELS_SCRIPT if any(record.answered for record in records) else ""
    return page("تقييم مجموعة الاختبار", intro + tables + cards + taking_grades, css=_RUN_CSS)


def _went_wrong(pair: tuple[Record, scoring.Scores]) -> bool:
    """Whether a question failed with an error, or one of the checks that can be made."""
    record, scores = pair
    return bool(record.error) or (scores.answered and not scores.every_check)


def table_html(of: scoring.Table) -> str:
    """A table of scores, as it is shown on a page."""
    head = "<tr><th></th>" + "".join(f"<th>{html.escape(name)}</th>" for name in of.columns)
    body = "".join(
        f"<tr><td>{html.escape(name)}</td>"
        + "".join(f"<td>{cell}</td>" for cell in scoring.cells(name, values))
        + "</tr>"
        for name, values in of.rows
    )
    # The table scrolls on its own on a narrow screen, instead of widening the page.
    return f'<div class="law-scroll"><table class="law-table">{head}</tr>{body}</table></div>'


def _run_card(
    number: int,
    record: Record,
    scores: scoring.Scores,
    status: dict[str, str],
    chunks: dict[str, Chunk],
) -> str:
    gold, cited = set(record.gold), set(record.cited)
    hits = "".join(
        article_details(
            chunks.get(article),
            f"#{rank} {chunks[article].citation_en if article in chunks else article}"
            f"  ({similarity:.2f})",
            _marks(article, gold, cited, status),
        )
        for rank, (article, similarity) in enumerate(
            zip(record.retrieved, record.scores, strict=True), start=1
        )
    )
    if record.answered:
        answer = answer_html(record.answer, missing=not record.found)
        expected = (
            f'<div class="law-latin law-line">A correct answer says: '
            f"{html.escape(record.expected)}</div>"
        )
        if not gold:
            expected = f'<div class="law-latin law-line">{_NO_ANSWER}</div>'
        cost = (
            f"Tokens: {record.prompt_tokens:,} in, {record.completion_tokens:,} out. "
            f"{record.seconds:.1f} s. Model: {html.escape(record.model)}"
        )
        verdict, label = _verdict(record), _GRADE.format(id=html.escape(record.id, quote=True))
    else:
        # A question that was only searched says so; one that failed has nothing to show.
        answer, expected, cost = (_SEARCH_ONLY if record.searched else ""), "", ""
        verdict = label = ""
    return _RUN_CARD.format(
        number=number,
        category=record.category,
        language=record.language,
        id=html.escape(record.id),
        direction="ltr" if record.language == "en" else "rtl",
        question=html.escape(record.question),
        checks=_checks(record, scores),
        answer=answer,
        expected=expected,
        verdict=verdict,
        label=label,
        hits=hits,
        cost=cost,
    )


def _verdict(record: Record) -> str:
    """What the judge said of an answer, when it was asked; nothing when it was not."""
    if record.judge_error:
        reason = html.escape(record.judge_error)
        return f'<div class="law-latin law-line law-verdict">Not graded: {reason}</div>'
    if not record.grade:
        return ""
    tone = {"right": True, "partly": None, "wrong": False}[record.grade]
    return (
        f'<div class="law-verdict">{_chip(f"judge: {record.grade}", good=tone)}'
        f'<span class="law-latin law-line">{html.escape(record.because)}</span></div>'
    )


def _marks(article: str, gold: set[str], cited: set[str], status: dict[str, str]) -> str:
    """The labels after an article of the search: whether it is one of the right ones, whether
    the answer relied on it, and whether its law is still in force."""
    marks = ""
    if article in gold:
        marks += '<span class="law-badge">right article</span>'
    if article in cited:
        marks += '<span class="law-badge">cited</span>'
    if status.get(article, "in_force") in scoring.NOT_IN_FORCE:
        marks += '<span class="law-badge">law not in force</span>'
    return marks


def _chip(text: str, good: bool | None = None) -> str:
    """One check as a label: plain, green when passed, red when failed."""
    tone = "" if good is None else " good" if good else " bad"
    return f'<span class="law-check{tone}">{html.escape(text)}</span>'


def _checks(record: Record, scores: scoring.Scores) -> str:
    """The checks of one question as labels, in the order they were made."""
    if record.pending:
        return _chip("not run yet")
    if record.error:
        return _chip(f"FAILED: {record.error}", good=False)
    chips = ""
    ranks = [
        rank for rank, article in enumerate(record.retrieved, start=1) if article in record.gold
    ]
    if scores.answerable:
        if scores.all_found:
            shown = "search: every right article found, at #" + ", ".join(map(str, ranks))
            chips += _chip(shown, good=True)
        else:
            found = f"search: {len(ranks)} of {len(record.gold)} right articles found"
            chips += _chip(found if ranks else "search: no right article found", good=False)
    if not record.answered:
        return chips + _chip("search only")
    if scores.answerable:
        found = "found" if record.found else "said not found, where the law has the answer"
        chips += _chip(found, good=record.found is True)
        if scores.all_cited:
            chips += _chip("every right article cited", good=True)
        else:
            right = len(set(record.gold) & set(record.cited))
            chips += _chip(f"cited {right} of {len(record.gold)} right articles", good=False)
    else:
        refused = record.found is False
        chips += _chip(
            "said the law has no answer" if refused else "gave an answer, where the law has none",
            good=refused,
        )
    if scores.old_law_cited:
        chips += _chip("cited an article of a law not in force", good=False)
    if scores.forbidden_cited:
        chips += _chip("cited a law it must not", good=False)
    chips += _chip("right language, by its letters", good=scores.right_script is True)
    return chips
