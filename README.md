# Egyptian Law RAG

A retrieval-augmented generation (RAG) assistant over Egyptian legislation. It answers in
English or Arabic, cites the exact article it relied on, and knows which version of a law
applied on a given date. Every change to the pipeline is scored against a fixed test set.

**Status: work in progress. Steps 1 to 3 are done: the data layer, search, answering with
citations, a chat interface (React), and a fixed test set. The baseline is measured (84% of the
108 tuning questions pass every check), and changes made one at a time have raised it to 98%.**

> This is a study project, not legal advice, and it is not affiliated with any Egyptian
> government body. The Official Gazette (الجريدة الرسمية) is the authoritative text. Always
> check an answer against the source linked with it.

## What makes it more than "chat with a PDF"

- **A conversation that asks back.** A follow-up is turned into a full question before anything
  is searched, and when the answer would change with a fact the user has not given, the assistant
  asks for it instead of guessing.
- **A reply shown as it is written.** The page says which step the turn is on, as the server
  reports it, and shows the answer while it arrives.
- **Citations at the article level.** Every answer names the law, its year and the article, never
  a chunk of an unnamed document.
- **Date awareness.** Repealed and superseded texts are kept with their dates, so the system can
  answer "which rule applied on that date?" (Labour Law 12/2003 was replaced by 14/2025 on
  1 September 2025). A text that later amendments changed is marked "amended": the system
  answers from it and says that the text is older than the amendments.
- **Arabic legal text, asked in three ways.** The texts are in formal Arabic. The test set (step 3)
  asks questions in English, formal Arabic and Egyptian Arabic.
- **Measured, not asserted.** A test set with the article each question should cite, and a
  before/after table for every improvement.
- **A data pipeline that distrusts its sources.** See below.

## Roadmap

| Step | What | Status |
| --- | --- | --- |
| 1 | Data: law registry, source loaders, article splitter, quality report | done |
| 2 | Baseline: embed, store, retrieve, answer with citations, chat interface | done |
| 3 | Test set: 53 questions in English, formal Arabic and Egyptian Arabic, each with the articles a correct answer must cite | done |
| 4 | Measure the baseline: retrieval scores, judge scores, citation accuracy | baseline done; the judge is written and to be checked against hand-made labels |
| 5 | Improve one change at a time and re-measure (chunking, hybrid search, reranking, query rewriting) | in progress |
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
| Constitution 2014 | Wikisource | 247 | 247 | the text is from before the 2019 amendments, so the law is marked "amended" |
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
uv run python -m egyptian_law_rag.testset                        # check the test set and show it on a page
uv run python -m egyptian_law_rag.evaluate --limit 6             # a few questions through the system, scored
uv run python -m egyptian_law_rag.app                            # a one-question page (Gradio)
uv run python -m egyptian_law_rag.web                            # the chat interface, on http://127.0.0.1:8000
```

The chat page is built once with Node.js (the LTS version from [nodejs.org](https://nodejs.org)):

```bash
cd frontend
npm install
npm run build
```

The index command embeds each article once (about half a million characters, a few cents at
OpenAI's list price) and keeps the vectors in `data/embeddings/`, so running it again costs
nothing.

Terminals on a Mac show Arabic with detached letters in the wrong order, so the search, answer
and test-set commands also write their results to a page (`data/last_search.html`,
`data/last_answer.html`, `data/last_tests.html`) and open it in the browser, where the text is
shown properly. Add `--no-open` to skip the browser. The commands run from any folder in the
project.

## Step 2: search and answer

- **One article is one chunk.** Its citation and chapter are placed in front of the text before
  embedding, so the vector carries where the text sits as well as what it says.
- **Two searches fill one list.** The search by meaning (embeddings) takes every place but the
  last: it is the better one. The search by words (BM25 over the articles' words, with Arabic
  spelling variants folded together) gets the last place, for what meaning misses: a short
  article, or a number the question names.
- **Vectors are cached.** Each article is embedded once, so rebuilding the index after a change
  to the data costs nothing for the articles that stayed the same.
- **The model answers in a fixed structure:** whether the articles answer the question, the
  answer itself, and the letters of the articles it relied on. A letter that names no article
  is dropped, and a "not found" carries no citations.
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

## The chat interface

A conversation, not a form. It is a React page (`frontend/`) talking to a small FastAPI server
(`egyptian_law_rag/web.py`), both in this repository.

```
دلوقتي أنا مديري رفدني، أعمل إيه؟
assistant: حسب قانون العمل حقوقك بعد الفصل بتختلف حسب نوع العقد وسنوات الخدمة.
           فهمني تفاصيل أكتر: كاتب عقد ولا لأ؟ واشتغلت كام سنة؟
لا، مفيش عقد واشتغلت سنتين
assistant: (the answer from the articles, with its sources)
```

Every message goes through three steps:

1. **Rewrite.** A message in a chat is rarely a full question: "لا، مفيش عقد" means nothing on
   its own. The model turns it, with the conversation so far, into one search query that stands
   on its own, in formal Arabic or in English.
2. **Search**, with that query.
3. **Answer**, with the recent conversation and the found articles. When the answer would change
   with a fact the user has not given (a written contract, years of service, the reason for a
   dismissal), the assistant says what the law provides in general and asks for it, in at most
   two questions. It never asks twice for something the user already said.

What the page has:

- A sidebar of past conversations, which are kept on disk and can be reopened or deleted.
- Arabic or English for the interface, with the whole page changing direction. Each message
  takes the direction of its own text, so an English answer reads correctly inside an Arabic
  conversation.
- The articles a reply relied on, shown open, with their status and a link to the source.
- Light and dark themes, and a layout for phone screens.
- If a message fails, it comes back to the input box with the reason and a way to try again.
- The reply is shown while it is written. Until the first word, the page says which step the
  turn is on, as the server reports it; then the text grows until the whole reply, with its
  sources, takes its place.

Each message makes two calls to the model (the rewrite and the answer), so it costs about twice
what the `answer` command costs.

**How the reply arrives while it is written.** The model is asked for a streamed answer, so
the server receives the JSON of the reply in pieces instead of all at once. A piece that ends
inside the answer cannot be read as JSON, so `answering.py` cuts the text of the answer out of
it by hand and gives only what is new: an Arabic letter that arrives as an escape cut in half
waits for its other half. The server passes each piece to the page over the same open request,
in the form browsers read back (server-sent events), and saves the reply when it is complete.
Two details are easy to miss there: the token counts are not sent with a streamed reply unless
they are asked for, and a message that waits for another to be answered must read the
conversation again, or saving it erases the earlier exchange.

To change the page and see the result as you save, run the server with `--no-browser`, and in
another terminal `cd frontend && npm run dev`.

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

## Step 3: the test set

"The assistant answers well" cannot be checked. A number can. The test set is what makes every
later change to the system something to measure instead of something to believe.

- **53 base questions, each in three languages:** English, formal Arabic and Egyptian Arabic,
  which makes 159 questions. The three share everything but the wording, so a difference
  between their scores is caused by the language, not by the question.
- **Five kinds of question.** A fact (12), a number (22), an answer spread over several
  articles (7), a question about which law applied on a date (2), and a question the law does
  not answer (10), such as the speed limit inside cities. On those, a correct answer says that
  the law does not cover it instead of guessing.
- **Every question carries what a correct answer must do:** the articles it must cite, what it
  has to say, and for the date questions a law it must not present as the law in force.
- **A third of the questions are an exam.** The base questions were split once, with a fixed
  seed and within each kind: 36 for tuning ("dev", 108 questions) and 17 kept back ("exam", 51
  questions). The exam side is never looked at while choosing a change, only to measure.
- **The questions were written from the articles**, after reading each law's text, not from
  what the model says about them.
- **The set checks itself.** `uv run python -m egyptian_law_rag.testset` refuses a set with a
  duplicate id, a question that cites an article missing from the dataset, a question whose
  number of citations does not fit its kind, a base question missing a language, or a split
  that leaves a question out. The test suite runs the same checks on the real set.
- **A page to read it on.** The same command writes `data/last_tests.html` and opens it: each
  question in its three languages, what a correct answer has to say, and the articles to cite
  with their text and a link to the source.

The files are `data/evaluation/tests.jsonl` (one question per line) and
`data/evaluation/split.json` (which base questions are for tuning and which are the exam). Once
the set has been measured, it stays as it is: a changed question would make the old numbers
mean something else.

## Step 4: measure

The `evaluate` command asks the system every question of one side of the split, keeps what came
out, and scores it.

```bash
uv run python -m egyptian_law_rag.evaluate --limit 6     # a few questions first: time and tokens
uv run python -m egyptian_law_rag.evaluate                # the dev side: 108 questions
uv run python -m egyptian_law_rag.evaluate --search-only  # the search alone, with no chat calls
```

- **Nothing paid for is lost.** A run is a file under `data/evaluation/runs/`, one line per
  question, written again after every question. Control + C stops it, and `--resume FILE`
  finishes it. A question that fails (quota, network) is marked, not lost, and does not stop
  the run.
- **The exam side is touched only at the milestones.** The default is the dev side.
  `--side exam` is for the baseline and for the final measurement: an improvement chosen by
  looking at the exam is no longer measured by it.
- **Scoring is a plain calculation on the saved file.** No model is called, so scoring a run
  again (`--show FILE`) is free, and a change to the scoring can be tried on old runs.

| Row of the table | What it asks |
| --- | --- |
| every check passed | all the checks below together, for one question |
| answer found when the law has it | the model did not say "not found" where the law answers |
| said the law has no answer, when it has none | it refused on the ten unanswerable questions instead of guessing |
| right article in the search (recall@k) | the share of the right articles that the search returned |
| every right article in the search | the same, required in full: for answers spread over several articles |
| first right article high in the list (MRR) | 1 divided by the position of the first right article, averaged; 1.0 means always first |
| right article cited, every right article cited | the answer relied on the articles it had to |
| article of a law not in force, cited | an answer built on a repealed law (lower is better) |
| law it must not cite, cited | for the questions about a date (lower is better) |
| answer in the letters of its language | Arabic letters for a question in Arabic, Latin for English. It cannot tell formal Arabic from Egyptian Arabic. |
| tokens per answer, seconds per answer | the cost |

- **A page sits next to the run** (`data/evaluation/runs/<run>.html`) with every question: the
  answer, what a correct answer has to say, and what the search found, with the right articles
  marked. Questions with a failed check come first. This is where to read *why* a number is
  what it is.

The tables are shown by language and by kind, so a weakness shows up where it is: for
example a recall that is high in English and low in Egyptian Arabic is a search problem, not
an answering problem.

### The judge

None of the checks above can decide whether an answer *says* the right thing: an answer can
cite the right article and still be wrong. That needs a reader. The judge is a model used as
that reader. For each saved answer it is given the question, the articles a correct answer must
rely on, what a correct answer has to say, and the other articles the answer relies on, and it
grades the answer "right", "partly" or "wrong" with one sentence saying why.

```bash
uv run python -m egyptian_law_rag.judge --run data/evaluation/runs/RUN.jsonl   # grade the answers not graded yet
uv run python -m egyptian_law_rag.judge --run RUN.jsonl --check               # compare with grades made by hand
```

- **It grades answers that already exist.** The grades are written into the run file, one
  answer at a time, and an answer that already has a grade is left alone (`--rejudge` grades
  them all again).
- **A model is lenient towards its own answers.** So the judge is trusted only as far as it
  agrees with grades made by hand. On the page of a run, every answer has three buttons,
  *right*, *partly* and *wrong*; the grades stay in the browser and one button saves them as
  `labels.jsonl`. Put that file at `data/evaluation/labels.jsonl` and run `--check`, which
  prints how often the judge agrees and lists every answer where it does not.
- **Another model can judge.** `JUDGE_MODEL` in `.env` names a model other than the one that
  writes the answers.
- **The grades are rows of the tables** ("graded right by the judge"), next to the automatic
  checks. They are not part of "every check passed": that stays a matter of what can be checked
  without a model.

Measured on the tuning side (`2026-12-28-1737-dev`), the judge grades 95% of the answers
right, 4% partly and 1% wrong. In English 100% are right, in formal Arabic 94% and in
Egyptian Arabic 92%. The "partly" grades are answers that had two things to say and said one.

**These grades have not been checked against labels made by hand.** The page and `--check`
are there for it, but no labels were made. What was done instead is weaker: every answer the
judge did not grade right (5), and a random 12 of those it did, were read in full by the
assistant who built the system. The 12 were all right, so the judge was not lenient there. Of
the 5, two grades were fair and three were stricter than a reader would be; in one of them the
expected answer asks for more than the question does. The judge's "right" can therefore be
read as reliable on this run, and its "partly" with some doubt.

### The baseline

The dev side, 108 questions, each answered once (`data/evaluation/runs/2026-12-28-1651-dev.jsonl`):

| Check | Result |
| --- | --- |
| every check passed | 84% |
| answer found when the law has it | 89% |
| said the law has no answer, when it has none | 100% |
| right article in the search (recall@k) | 97% |
| every right article in the search | 93% |
| first right article high in the list (MRR) | 0.77 |
| right article cited | 84% |
| every right article cited | 80% |
| answer in the letters of its language | 100% |
| tokens and seconds per answer | 2,100 and 3.1 |

The three languages score the same (83%, 86%, 83%): a question in Egyptian Arabic does as well
as one in English. By kind, questions with a number in the answer and questions the law does
not answer both pass 100%.

Of the 17 questions that failed, 11 were about the Constitution, 3 could not find the article
with a notice period, and 3 could not find the article that repealed the old labour law.

## Step 5: improve, one change at a time

Each change is made for a reason the measurement showed, and measured again on the same
questions afterwards. The exam side is not looked at until the end.

| # | Change | Why | Before | After |
| --- | --- | --- | --- | --- |
| 1 | Articles are labelled `[A]`, `[B]`… instead of `[1]`, `[2]`… | The first 6 questions showed the model citing "2" for "Article 2", which named the second article of the list, one of a repealed law | right article cited 0%; a repealed law cited 50% | 100%; 0% (the same 6 questions) |
| 2 | The Constitution's text is marked "amended" instead of "superseded" | 11 of the 17 failed questions: the model refused to answer from a law it was told was superseded | every check passed 84% | 94%: those 11 fixed, none broken (`2026-12-28-1703-dev`) |
| 3a | The search returns 12 articles instead of 8 | The 6 questions still failing were all search misses; the article on the notice period sat at 9th to 11th place | every right article in the search 93% | 95% (search only) |
| 3b | The last place goes to the best article by words | The article that repealed the old labour law was not in the top 60 by meaning, but its "12" and "2003" are in the question | every right article in the search 95% | 98% (search only, `2026-12-28-1715-dev-search`) |
| 4 | The sentence about amendments is said only of an article the answer relies on | Reading the answers by eye found three that called a current text outdated, which no check could see | answers calling a current text outdated: 3% | 0%; the run passes 98% under every check (`2026-12-28-1737-dev`) |

A fix to the index came with the second change: it had judged itself up to date from the
articles' ids and texts alone, so a corrected status never reached it.

The search changes were measured without a model call: the questions of the tuning side were
already embedded, so `--search-only` over them costs nothing. Measured on the answers
afterwards, every check passed went from 94% to 98%: the four questions the change was made
for were fixed, and none broke (`2026-12-28-1719-dev`). It costs a third more tokens per
answer (2,157 to 2,868) and no more time.

Then the 87 answers of that run were read by eye, each against what a correct answer has to
say. None was wrong. But three ended with "this is the version before the amendments" although
the article they relied on is the current one: with an amended article among the twelve given,
the model added the sentence even when it had not used that article. That is now a check, so
under the checks as they are, that run passes 95%, and the instruction was tightened. The next
run, with the tightened instruction, passes 98% under every check. This is what the checks
cannot replace: a number only shows what it was told to look for.

**Tried and dropped: blending the two orders everywhere.** The standard way to combine a search
by meaning with a search by words is reciprocal rank fusion, where a place in either list adds
to an article's score. Measured on the tuning questions, it lowered the score: the right
article was first in 57% of the questions instead of 60%, because articles found by words
pushed down better ones. Words are too noisy here, with questions phrased as people speak and
articles written as laws are. So meaning keeps the first places.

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
  retrieval.py             searches the index for a question, and combines the two searches
  keywords.py              the search by words: how words are read, and BM25
  index.py, search.py      the index and search commands
  answering.py             the rules given to the model, and the structure it must answer in
  answer.py                the answer command
  report.py                the results as web pages, where Arabic shows properly
  app.py                   the one-question page (Gradio)
  conversations.py         what was said in each chat, kept on disk
  chat.py                  one turn of a conversation: rewrite, search, answer
  web.py                   the server behind the chat interface, passing a reply on piece by piece
  testset.py               the test set: how it is loaded, checked and shown on a page
  evaluate.py              the command that runs the set through the system and scores it
  runs.py                  what a run kept: one record per question, saved after each one
  scoring.py               the scores, as a plain calculation on a saved run
  judge.py                 grades the answers of a saved run, and compares with hand-made grades
frontend/                  the chat page: React and TypeScript, built with Vite
tests/                     264 tests; all run offline, without an API key
data/processed/            the built dataset and its quality report
data/evaluation/           the test set: the questions, and the split into tuning and exam
data/evaluation/runs/      one file per run of the set: what the system answered for each question
```

## Sources and licensing

- [Arabic Wikisource](https://ar.wikisource.org/wiki/تصنيف:قوانين_مصر): transcriptions of the
  Constitution 2014, Labour Law 12/2003 and Social Insurance Law 148/2019.
- [Ministry of Finance](https://media.mof.gov.eg/mof-prd/qanwn_aleml_2025_14_f8e36d8b4f.pdf):
  Labour Law 14/2025 as printed in the Official Gazette, issue 18 of 3 May 2025.

Legal texts are official publications. Before publishing the dataset itself, confirm the
licensing position for the Wikisource transcriptions. No licence has been chosen for this
repository yet.
