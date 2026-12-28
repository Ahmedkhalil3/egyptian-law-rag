# Egyptian Law RAG

A retrieval-augmented generation (RAG) assistant over Egyptian legislation. It answers in
English or Arabic, names the exact article it relied on, and knows which version of a law
applied on a given date. Every change to the pipeline is scored against a fixed test set
before it is kept.

[![Chat in Egyptian Arabic: the assistant asks back, then answers from the articles](docs/screenshots/chat-ar.png)](docs/screenshots/chat-ar.png)

> This is a study project, not legal advice, and it is not affiliated with any Egyptian
> government body. The Official Gazette (الجريدة الرسمية) is the authoritative text. Always
> check an answer against the source linked with it.

## Results

Two sides of one test set: 53 questions, each in English, formal Arabic and Egyptian Arabic.
Changes are chosen on the tuning side. The exam side was measured once, at the end.

| Check | Tuning side (108 questions) | Exam side (51 questions) |
| --- | --- | --- |
| **Every check passed** | **98%** | **96%** |
| Right article found by the search (recall@k) | 99% | 100% |
| Every right article found | 98% | 100% |
| First right article high in the list (MRR) | 0.77 | 0.87 |
| Every right article cited by the answer | 98% | 95% |
| Said "the law does not cover this" when it does not | 100% | 100% |
| Answer in the letters of its language | 100% | 100% |
| Answer built on a repealed law | 2% | 0% |
| Calls a current text outdated | 0% | 0% |
| Graded right by the judge | 95% | not graded yet |
| Tokens per answer, in and out | 2,890 | 2,877 |

The baseline was 84%. The improvements and the numbers behind them are in
[docs/evaluation.md](docs/evaluation.md), including one idea that was tried and dropped
because the score went down.

## What makes it different

- **Measured, not asserted.** A test set where every question carries the articles a correct
  answer must cite, an untouched exam side, and a before/after number for every change.
- **Citations at the article level.** Every answer names the law, its year and the article,
  never a chunk of an unnamed document.
- **Date awareness.** Repealed and superseded texts are kept with their dates, so the system
  can answer "which rule applied on that date?" (Labour Law 12/2003 was replaced by 14/2025
  on 1 September 2025). A text that later amendments changed is marked "amended": the system
  answers from it and says that the text is older than the amendments.
- **A conversation that asks back.** A follow-up is turned into a full question before
  anything is searched. When the answer would change with a fact the user has not given, the
  assistant asks for it instead of guessing.
- **Arabic legal text, asked in three ways.** The texts are in formal Arabic. The test set
  asks questions in English, formal Arabic and Egyptian Arabic, and the tables are split by
  language, so a weakness shows up where it is.
- **A data pipeline that distrusts its sources.** Volunteer transcriptions and text extracted
  from official PDFs are both checked before an article is indexed.
- **A reply shown while it is written**, with the step the turn is on reported by the server.

## How it works

```mermaid
flowchart LR
    subgraph data[Data]
        W[Wikisource pages] --> T[Text brought to disk once]
        P[Official PDFs] --> R1[Text extraction and repair] --> T
        T --> S[Split into articles]
        S --> Q[Quality report]
        Q --> D[(articles.jsonl)]
    end
    subgraph search[Search]
        D --> E[Embeddings, cached on disk] --> V[(Vector store)]
        D --> K[Word index, BM25]
        QN[Question] --> H
        V --> H[12 articles: by meaning, last place by words]
        K --> H
    end
    subgraph answer[Answer]
        H --> M[Chat model answers in a fixed structure]
        M --> A[Answer with the articles it cited]
    end
    subgraph evaluate[Evaluation]
        TS[Test set: 159 questions] --> RUN[Run and save every answer]
        RUN --> C[Checks without a model: recall, citations, refusal, language]
        RUN --> J[Judge model: right, partly or wrong]
    end
```

Each step is described in its own document:

- [docs/data-pipeline.md](docs/data-pipeline.md): sources, splitting into articles, quality checks, law statuses.
- [docs/search-and-answer.md](docs/search-and-answer.md): the two searches, the fixed answer structure, the rules given to the model.
- [docs/chat.md](docs/chat.md): the conversation turn, asking back, the server, and how a reply streams to the page.
- [docs/evaluation.md](docs/evaluation.md): the test set, every row of the tables, the judge, and each experiment.

## The chat interface

A React page talking to a small FastAPI server, in Arabic or English, with the whole page
changing direction. The list of chats can be shown or hidden (the button, or Control + B), and
the choice is remembered. The articles a reply relied on are shown with their status and a
link to the source.

| English, list of chats hidden | On a phone |
| --- | --- |
| ![English question with its answer and source](docs/screenshots/chat-en.png) | ![The same page at the width of a phone](docs/screenshots/chat-phone.png) |

Every message goes through three steps: the model rewrites it into one search query that
stands on its own, the articles nearest to that query are found, and the model answers with
the recent conversation and the articles in front of it.

## Quick start

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), and [Node.js](https://nodejs.org)
(the LTS version) for the chat page.

```bash
cp .env.example .env      # then put your OpenAI key in it
uv sync
uv run pytest                                                   # 268 tests, offline
uv run python -m egyptian_law_rag.ingest                        # build the article dataset
uv run python -m egyptian_law_rag.index                         # embed the articles (a few cents, once)
uv run python -m egyptian_law_rag.answer "كم يوم الإجازة السنوية؟"
uv run python -m egyptian_law_rag.evaluate --limit 6            # a few questions, scored
```

For the chat page:

```bash
cd frontend && npm install && npm run build && cd ..
uv run python -m egyptian_law_rag.web                           # http://127.0.0.1:8000
```

Commands on a Mac show Arabic badly in the terminal, so the search, answer and test-set
commands also write their results to a page under `data/` and open it. Add `--no-open` to
skip that.

## Project layout

```
laws.toml                  the registry of laws and sections
egyptian_law_rag/
  registry.py              loads and checks laws.toml
  sources.py               brings a law's text to disk (Wikisource page or official PDF)
  wikisource.py            Wikisource API client with a local cache
  pdftext.py               extracts and cleans the text of an official PDF
  normalize.py             Arabic text normalisation (digits, diacritics, spelling variants)
  articles.py              splits a law into numbered articles
  ingest.py                the command that builds the dataset, one file per law
  chunks.py                one article as the unit of search and of citation
  embeddings.py            text to vectors (OpenAI), with a cache of vectors on disk
  vector_store.py          stores chunks and finds the ones nearest to a vector
  keywords.py              the search by words: how words are read, and BM25
  retrieval.py             searches the index for a question, and combines the two searches
  answering.py             the rules given to the model, and the structure it must answer in
  chat.py                  one turn of a conversation: rewrite, search, answer
  web.py                   the server behind the chat interface, passing a reply on piece by piece
  testset.py, evaluate.py  the test set, and the command that runs it and scores it
  runs.py, scoring.py      what a run kept, and the scores as a plain calculation on it
  judge.py                 grades the answers of a saved run, and compares with hand-made grades
  report.py                the results as web pages, where Arabic shows properly
frontend/                  the chat page: React and TypeScript, built with Vite
tests/                     268 tests; all run offline, without an API key
docs/                      the longer documents, and the screenshots
data/processed/            the built dataset and its quality report
data/evaluation/           the test set, the split into tuning and exam, and every run
```

## Limitations

- **Four laws.** The Constitution of 2014, Labour Law 14/2025, the Social Insurance Law
  148/2019, and the repealed Labour Law 12/2003, kept so that old rules can be told apart
  from current ones.
- **The judge is not validated against grades made by hand.** Its grades were checked by
  reading the answers instead; see [docs/evaluation.md](docs/evaluation.md).
- **A number only shows what it was told to look for.** Reading the answers by eye found a
  mistake that no check could see; it is a check now, but others may exist.
- **The chat is not in the measured set.** The numbers are for single questions.
- **Texts are as old as their source.** The Constitution text predates the 2019 amendments
  and is marked "amended". The text of Labour Law 12/2003 is incomplete and unreliable.

## What comes next

- **More laws, and court rulings.** The research is done: one open source
  ([mksegypt.org](https://mksegypt.org), CC BY 4.0) holds 1,094 laws with a status and 4,574
  rulings of the Supreme Constitutional Court, the Supreme Administrative Court and the Court
  of Cassation, as readable text. The state databases need a subscription and one of them
  forbids automated tools. No free source gives the consolidated text of an amended law. An
  expansion would need fetching that can stop and resume, quality checks on every law, an
  index that grows without starting over, and new test questions; the score can be expected
  to fall before it recovers.
- **Grades made by hand** for a sample of answers, and `judge --check` against them.
- **An official text** for Labour Law 12/2003, and the repair of two words left split by the
  print layout (Articles 124 and 156 of Labour Law 14/2025).
- **A deployed demo.**

## Sources and licensing

- [Arabic Wikisource](https://ar.wikisource.org/wiki/تصنيف:قوانين_مصر): transcriptions of the
  Constitution of 2014, Labour Law 12/2003 and the Social Insurance Law 148/2019, by its
  contributors under CC BY-SA 4.0.
- [Ministry of Finance](https://media.mof.gov.eg/mof-prd/qanwn_aleml_2025_14_f8e36d8b4f.pdf):
  Labour Law 14/2025 as printed in the Official Gazette, issue 18 of 3 May 2025.

The texts of laws are official documents. The code is under the [MIT license](LICENSE).
