# Search and answer

## One article is one chunk

The unit of retrieval is the article, because the article is also the unit of citation: an
answer has to be able to say "Article 113 of Law 14 of 2025". The citation and the chapter
headings are placed in front of the article text before embedding, so the vector carries
where the text sits as well as what it says.

## Two searches fill one list

- **The search by meaning** (embeddings from `text-embedding-3-large`, 3,072 dimensions,
  cosine distance in a Chroma collection) takes every place but the last. It is the better
  one: it finds an article although the question uses none of its words.
- **The search by words** (BM25 over the articles' words, with Arabic spelling variants
  folded together) gets the last place, for what meaning misses: a short article, or a number
  the question names. The article that repealed the old labour law was not in the top 60 by
  meaning, but its "12" and "2003" are in the question.
- **Twelve articles** are returned. With eight, 7% of the tuning questions did not get the
  right article; with twelve, 5% did not before the last place went to the search by words.

**Tried and dropped: blending the two orders everywhere.** The standard way to combine a
search by meaning with a search by words is reciprocal rank fusion, where a place in either
list adds to an article's score. Measured on the tuning questions, it lowered the score: the
right article was first in 57% of the questions instead of 60%, because articles found by
words pushed down better ones. Words are too noisy here, with questions phrased as people
speak and articles written as laws are. So meaning keeps the first places.

Vectors are cached: each article is embedded once, so rebuilding the index after a change to
the data costs nothing for the articles that stayed the same.

```bash
uv run python -m egyptian_law_rag.search "إجازة سنوية"                       # find articles
uv run python -m egyptian_law_rag.search "annual leave" --section work --k 3
uv run python -m egyptian_law_rag.answer "كم يوم الإجازة السنوية؟"           # answer
uv run python -m egyptian_law_rag.index --rebuild                             # embed again
```

## The model answers in a fixed structure

The chat model receives the question and the found articles, nothing else, and has to answer
in a structure with three fields:

| Field | Meaning |
| --- | --- |
| `found` | whether the given articles answer the question |
| `answer` | the answer, in the language of the question |
| `cited` | the letters of the articles the answer relies on |

The articles are labelled `[A]`, `[B]`, … and the answer names letters. A letter that names
no article is dropped, and a "not found" carries no citations. The answer is then checked
without a model: were the right articles cited, was a repealed law cited, is the answer in
the letters of its language.

## The rules given to the model

1. Use only the given articles. Add nothing remembered from elsewhere.
2. If the articles do not contain the answer, set `found` to false and say so in one
   sentence. Never guess.
3. Answer in the language of the question: English for an English question, clear simple
   formal Arabic for a question in formal or Egyptian Arabic.
4. Give numbers, time limits and conditions exactly as the articles state them. Do not
   round, and do not infer what the articles do not say.
5. Name every article relied on inside the answer, and put its letter in `cited`.
6. A repealed or superseded law is not the current law: answer from the current one, and
   mention the older rule only to point out that it changed. A law marked as amended is
   still in force: answer from its articles, and only when you rely on one of them say once
   that that text is the version before the amendments.
7. Be direct: start with the answer, then the conditions and the exceptions. Say in one
   short sentence that this explains the law and is not legal advice.

Every rule came out of a measured failure; [evaluation.md](evaluation.md) has the table.

## Why letters

The first real run had the articles labelled `[1]`, `[2]`, … and the model answered
`"cited": 2` for "Article 2". The system read that as the second article of the list, which
was Article 2 of a repealed law, and showed it as the source of a correct answer. Letters
cannot be confused with article numbers, so articles are known by letters.

## Every answer shows what the model was given

The answer page lists the articles the search found, best first, with the ones the answer
relied on marked. When an answer is wrong, that shows whether the search or the answering is
to blame. Tokens are counted for every answer, so the cost of a change can be measured.

## The one-question page

`uv run python -m egyptian_law_rag.app` shows a web interface (Gradio) with a section
selector built from the registry and example questions. The question box, the answer and
every list in it take the direction of their own text, so Arabic and English both read
correctly on the same page. The model's Markdown is turned into HTML with raw HTML disabled.
When the default port is busy, a free one is picked. Stop it with Control + C.
