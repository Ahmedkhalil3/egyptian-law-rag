# Egyptian Law RAG

A retrieval-augmented generation (RAG) assistant over Egyptian legislation. It answers in
English or Arabic, cites the exact article it relied on, and knows which version of a law
applied on a given date. Every change to the pipeline is scored against a fixed test set.

**Status: work in progress. Steps 1 and 2 are done: the data layer, search, answering with
citations, and a web interface. The test set is next.**

> This is a study project, not legal advice, and it is not affiliated with any Egyptian
> government body. The Official Gazette (الجريدة الرسمية) is the authoritative text. Always
> check an answer against the source linked with it.

## What makes it more than "chat with a PDF"

- **Citations at the article level.** Every answer names the law, its year and the article, never
  a chunk of an unnamed document.
- **Date awareness.** Repealed and superseded texts are kept with their dates, so the system can
  answer "which rule applied on that date?" (Labour Law 12/2003 was replaced by 14/2025 on
  1 September 2025).
- **Arabic legal text, asked in three ways.** The texts are in formal Arabic. The test set (step 3)
  asks questions in English, formal Arabic and Egyptian Arabic.
- **Measured, not asserted.** A test set with the article each question should cite, and a
  before/after table for every improvement.
- **A data pipeline that distrusts its sources.** See below.

## Roadmap

| Step | What | Status |
| --- | --- | --- |
| 1 | Data: law registry, source loaders, article splitter, quality report | done |
| 2 | Baseline: embed, store, retrieve, answer with citations, web interface | done |
| 3 | Test set: 100+ questions in English, formal Arabic and Egyptian Arabic | next |
| 4 | Measure the baseline: retrieval scores, judge scores, citation accuracy | |
| 5 | Improve one change at a time and re-measure (chunking, hybrid search, reranking, query rewriting) | |
| 6 | Deployed demo and final write-up | |

## Step 1: the data layer

There is no complete, free, machine-readable collection of Egyptian laws. The texts were
collected from two kinds of source, and the pipeline checks both.

- **`laws.toml`** is the registry. It lists every law with its number, year, section, status,
  dates, and where its text comes from. Covering one more law means adding one block there.
- **Wikisource** pages give clean text but are volunteer transcriptions, of uneven quality.
- **Official PDFs** are authoritative, but their text layers are messy. The PDF loader
  (using `pypdfium2`) drops the running header from every page, puts list numbers back in
  order ("1-" not "-1"), and rejoins words that the printed line stretched apart
  ("وفق ا" becomes "وفقا").
- **The splitter** turns a law into numbered articles. It handles articles written as headings or
  as line starts, numbers written with Arabic-Indic digits or as words ("المادة الحادية عشرة"),
  a short issuing law followed by the code it enacts (which numbers its articles from 1 again),
  and sentences in PDFs that happen to start a line with "المادة (143) من هذا القانون".
- **The ingest command** writes `data/processed/articles.jsonl` and prints a quality report:
  missing articles, repeated or out-of-order numbers, a parsed count that differs from the
  official count, and articles that contain an ellipsis (a sign the text was shortened).

### Current state of the data

| Law | Source | Articles parsed | Official count | Reported problems |
| --- | --- | --- | --- | --- |
| Labour Law 14/2025 | Official PDF (Ministry of Finance) | 13 + 298 | 298 | at least one word left split by the print layout ("كا ملة" in Article 124) |
| Constitution 2014 | Wikisource | 247 | 247 | none found |
| Social Insurance 148/2019 | Wikisource | 7 + 169 | 170 | article 20 is missing from the page |
| Labour Law 12/2003 | Wikisource | 8 + 224 | 262 | unreliable: stops at 257, 33 numbers missing before that, at least one number wrong |

The first number for a law with two parts is the issuing law; the second is the code itself.

Finding these problems was the point of the quality report. The Wikisource page for Labour Law
14/2025 turned out to be a shortened rewrite (64 of its articles contained ellipses), so that law
was switched to the official PDF. The old Labour Law should be replaced with an official text
(read by OCR) before it is relied on.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env      # then put your OpenAI key in it; needed from step 2 on
uv sync
uv run pytest
uv run python -m egyptian_law_rag.ingest                       # build the article dataset
uv run python -m egyptian_law_rag.index                       # embed the articles (a few cents, once)
uv run python -m egyptian_law_rag.search "إجازة سنوية"         # find articles, without answering yet
uv run python -m egyptian_law_rag.answer "كم يوم الإجازة السنوية؟"   # answer from the articles found
uv run python -m egyptian_law_rag.app                            # the web interface, on a local address
```

The index command embeds each article once (about half a million characters, a few cents at
OpenAI's list price) and keeps the vectors in `data/embeddings/`, so running it again costs
nothing.

Terminals on a Mac show Arabic with detached letters in the wrong order, so the search and
answer commands also write their results to a page (`data/last_search.html`,
`data/last_answer.html`) and open it in the browser, where the text is shown properly. Add
`--no-open` to skip the browser. The commands run from any folder in the project.

## Step 2: search and answer

- **One article is one chunk.** Its citation and chapter are placed in front of the text before
  embedding, so the vector carries where the text sits as well as what it says.
- **Vectors are cached.** Each article is embedded once, so rebuilding the index after a change
  to the data costs nothing for the articles that stayed the same.
- **The model answers in a fixed structure:** whether the articles answer the question, the
  answer itself, and the labels of the articles it relied on. A label it invented is dropped,
  and a "not found" carries no citations.
- **Seven rules** in the prompt: use only the given articles; say when they do not answer the
  question; answer in the language of the question (English, or formal Arabic for a question in
  formal or Egyptian Arabic); keep numbers and time limits exactly as written; name each article
  relied on inside the answer; prefer the law in force over a repealed one; keep the
  legal-advice note to one sentence.
- **Every answer page shows exactly what the model was given.** When an answer is wrong, that
  shows whether the search or the answering is to blame.
- **Tokens are counted** for every answer, so the cost of a change can be measured.
- **A web interface** (Gradio) with a section selector built from the registry and example
  questions. The question box, the answer and every list in it take the direction of their own
  text, so Arabic and English both read correctly on the same page. The model's Markdown is
  turned into HTML with raw HTML disabled. When the default port is busy, a free one is picked.

Stop the interface with Control + C.

Useful variations:

```bash
uv run python -m egyptian_law_rag.ingest --refresh            # download the sources again
uv run python -m egyptian_law_rag.ingest --law labour-14-2025
uv run python -m egyptian_law_rag.index --rebuild             # embed everything again
uv run python -m egyptian_law_rag.search "annual leave" --section work --k 3
```

Downloaded sources are cached under `data/raw/` and are not committed. Each parsed article
records where it came from (a Wikisource revision id or the SHA-256 of the PDF), so the dataset
can be reproduced.

## Layout

```
laws.toml                  the registry of laws and sections
egyptian_law_rag/
  registry.py              loads and checks laws.toml
  sources.py               brings a law's text to disk (Wikisource page or official PDF)
  wikisource.py            Wikisource API client with a local cache
  pdftext.py               extracts and cleans the text of an official PDF
  normalize.py             Arabic text normalisation (digits, diacritics, spelling variants)
  ordinals.py              "الرابعة عشرة" -> 14
  articles.py              splits a law into numbered articles
  ingest.py                the command that builds data/processed/articles.jsonl
  config.py                settings, read from the environment and from .env
  chunks.py                one article as the unit of search and of citation
  embeddings.py            text to vectors (OpenAI), with a cache of vectors on disk
  vector_store.py          stores chunks and finds the ones nearest to a vector
  retrieval.py             searches the index for a question
  index.py, search.py      the index and search commands
  answering.py             the rules given to the model, and the structure it must answer in
  answer.py                the answer command
  report.py                the results as web pages, where Arabic shows properly
  app.py                   the web interface
tests/                     118 tests; all run offline, without an API key
data/processed/            the built dataset and its quality report
```

## Sources and licensing

- [Arabic Wikisource](https://ar.wikisource.org/wiki/تصنيف:قوانين_مصر): transcriptions of the
  Constitution 2014, Labour Law 12/2003 and Social Insurance Law 148/2019.
- [Ministry of Finance](https://media.mof.gov.eg/mof-prd/qanwn_aleml_2025_14_f8e36d8b4f.pdf):
  Labour Law 14/2025 as printed in the Official Gazette, issue 18 of 3 May 2025.

Legal texts are official publications. Before publishing the dataset itself, confirm the
licensing position for the Wikisource transcriptions. No licence has been chosen for this
repository yet.
