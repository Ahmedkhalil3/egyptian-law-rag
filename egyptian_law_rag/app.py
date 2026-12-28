"""The web interface: type a question, read the answer and the articles it relies on.

    uv run python -m egyptian_law_rag.app        # opens the browser on a local address

Built with Gradio. The question box and the answer follow the direction of
whatever is written in them, so Arabic and English both read correctly.
"""

from __future__ import annotations

import argparse

import gradio as gr

from egyptian_law_rag import report
from egyptian_law_rag.answering import Answerer, Response, open_answerer
from egyptian_law_rag.config import MissingApiKeyError, get_settings
from egyptian_law_rag.registry import load_registry
from egyptian_law_rag.retrieval import Retriever, open_retriever

ALL_SECTIONS = "all"

ALL_SECTIONS_LABEL = "كل الأقسام · All sections"

EXAMPLES = [
    ["كم يوم الإجازة السنوية للعامل؟", ALL_SECTIONS],
    ["لو مديري مدينيش إجازتي السنوية أعمل إيه؟", ALL_SECTIONS],
    ["How many hours is the working week?", "work"],
    ["ما الحماية التي يكفلها الدستور للتعليم؟", "constitution"],
]

# The cards and the answer come from the pages. The rest makes the question box follow the
# direction of its own text: "plaintext" takes it from the first strong character, so an
# Arabic question is typed right-to-left and an English one is not.
APP_CSS = (
    report.CARD_CSS
    + """
.law-header h1 { font-size: 1.6rem; margin-bottom: 0.2rem; }
.law-header p { margin-top: 0; }
.question textarea { unicode-bidi: plaintext; text-align: start; font-size: 1.05rem; }
.law-foot { color: #57606a; font-size: 0.9rem; text-align: center; }
"""
)

THEME = gr.themes.Soft(primary_hue="teal", neutral_hue="stone")

_HEADER = """
<h1 dir="auto">مساعد القانون المصري</h1>
<p dir="auto">اسأل بالعربية أو بالإنجليزية عن قانون العمل والتأمينات الاجتماعية أو الدستور.
الإجابة مأخوذة من نص القانون، مع ذكر المادة التي اعتمدت عليها.</p>
"""

_FOOT = (
    '<p dir="auto">هذا المشروع تعليمي وليس استشارة قانونية. '
    "راجع دائمًا النص في مصدره الرسمي.</p>"
    '<p dir="auto">A study project, not legal advice. Always check the text at its source.</p>'
)


def section_choices() -> list[tuple[str, str]]:
    """The sections of the registry, after a first choice that covers all of them."""
    sections = load_registry().sections
    return [(ALL_SECTIONS_LABEL, ALL_SECTIONS)] + [
        (f"{section.title_ar} · {section.title_en}", section.id) for section in sections
    ]


def ask(
    retriever: Retriever, answerer: Answerer, question: str, section: str
) -> tuple[str, str, str]:
    """Answer one question. Returns the answer, a line about it, and the sources as cards."""
    question = question.strip()
    if not question:
        raise gr.Error("اكتب سؤالًا أولًا. / Type a question first.")
    results = retriever.search(question, section=None if section == ALL_SECTIONS else section)
    response = answerer.answer(question, results)
    return answer_block(response), info_line(response), sources_block(response)


def answer_block(response: Response) -> str:
    return '<div class="law-subheading">الإجابة · Answer</div>' + report.answer_html(
        response.answer, missing=not response.found
    )


def sources_block(response: Response) -> str:
    """The articles the answer relies on, under a heading; nothing when there are none."""
    if not response.sources:
        return ""
    heading = '<div class="law-subheading">المصادر التي اعتمد عليها الإجابة · Sources</div>'
    return heading + report.cards(response.sources)


def info_line(response: Response) -> str:
    """One line saying whether an answer was found, and what it cost."""
    count = len(response.sources)
    if response.found:
        state = (
            f"تم العثور على إجابة · Answer found. "
            f"المواد التي استند إليها: {count} · Articles cited: {count}."
        )
    else:
        state = "لم يُعثر على إجابة في القوانين المحملة · Not found in the loaded laws."
    tokens = f"{response.prompt_tokens:,} tokens in, {response.completion_tokens:,} out"
    return (
        f'<div class="law-line"><span>{state}</span>'
        f' · <span class="law-latin">{tokens}</span></div>'
    )


def build_demo(retriever: Retriever | None = None, answerer: Answerer | None = None) -> gr.Blocks:
    """The interface, wired to ``retriever`` and ``answerer`` (the real ones by default)."""
    retriever = retriever or open_retriever()
    answerer = answerer or open_answerer()

    def handle(question: str, section: str) -> tuple[str, str, str]:
        return ask(retriever, answerer, question, section)

    # The theme and the styles are passed to launch(), which is where Gradio 6 takes them.
    with gr.Blocks(
        title="مساعد القانون المصري · Egyptian Law Assistant", analytics_enabled=False
    ) as demo:
        gr.HTML(_HEADER, elem_classes=["law-header"])
        with gr.Row():
            question = gr.Textbox(
                label="السؤال · Question",
                placeholder="اكتب سؤالك هنا…  /  Type your question here…",
                lines=2,
                scale=4,
                autofocus=True,
                elem_classes=["question"],
            )
            section = gr.Dropdown(
                choices=section_choices(), value=ALL_SECTIONS, label="القسم · Section", scale=2
            )
            button = gr.Button("اسأل · Ask", variant="primary", scale=1)
        # HTML blocks cannot carry a label, so the headings are part of their content.
        answer = gr.HTML()
        info = gr.HTML(elem_classes=["law-info"])
        sources = gr.HTML()
        gr.Examples(examples=EXAMPLES, inputs=[question, section], label="أمثلة · Examples")
        gr.HTML(_FOOT, elem_classes=["law-foot"])

        gr.on(
            triggers=[button.click, question.submit],
            fn=handle,
            inputs=[question, section],
            outputs=[answer, info, sources],
            api_name="ask",
        )
    return demo


def start(demo: gr.Blocks, **launch_arguments) -> None:
    """Show the interface with its theme and its styles (Gradio 6 takes them at launch)."""
    demo.launch(theme=THEME, css=APP_CSS, **launch_arguments)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Start the web interface.")
    parser.add_argument(
        "--port", type=int, help="port to listen on; a free one is picked when this is left out"
    )
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args(argv)

    try:
        retriever = open_retriever(get_settings())
        answerer = open_answerer(get_settings())
    except MissingApiKeyError as error:
        # One readable line instead of a traceback.
        raise SystemExit(str(error)) from None
    if retriever.store.count == 0:
        raise SystemExit(
            "The index is empty. Build it first: uv run python -m egyptian_law_rag.index"
        )
    # Local address only: the interface is for the person at this computer.
    launch_arguments: dict = {"server_name": "127.0.0.1", "inbrowser": not args.no_browser}
    if args.port is not None:
        launch_arguments["server_port"] = args.port
    try:
        start(build_demo(retriever, answerer), **launch_arguments)
    except OSError as error:
        raise SystemExit(
            f"The port could not be used ({error}). Leave out --port and a free one is picked."
        ) from None


if __name__ == "__main__":
    main()
