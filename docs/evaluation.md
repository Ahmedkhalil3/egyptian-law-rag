# Evaluation

"The assistant answers well" cannot be checked. A number can. The test set is what makes
every later change to the system something to measure instead of something to believe.

## The test set

- **53 base questions, each in three languages:** English, formal Arabic and Egyptian Arabic,
  which makes 159 questions. The three share everything but the wording, so a difference
  between their scores is caused by the language, not by the question.
- **Five kinds of question.** A fact (12), a number (22), an answer spread over several
  articles (7), a question about which law applied on a date (2), and a question the law does
  not answer (10), such as the speed limit inside cities. On those, a correct answer says
  that the law does not cover it instead of guessing.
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
`data/evaluation/split.json` (which base questions are for tuning and which are the exam).
Once the set has been measured, it stays as it is: a changed question would make the old
numbers mean something else.

## Measure

The `evaluate` command asks the system every question of one side of the split, keeps what
came out, and scores it.

```bash
uv run python -m egyptian_law_rag.evaluate --limit 6     # a few questions first: time and tokens
uv run python -m egyptian_law_rag.evaluate                # the dev side: 108 questions
uv run python -m egyptian_law_rag.evaluate --search-only  # the search alone, with no chat calls
uv run python -m egyptian_law_rag.evaluate --side exam    # only to measure, never to tune
```

- **Nothing paid for is lost.** A run is a file under `data/evaluation/runs/`, one line per
  question, written again after every question. Control + C stops it, and `--resume FILE`
  finishes it. A question that fails (quota, network) is marked, not lost, and does not stop
  the run.
- **The exam side is touched only at the milestones.** The default is the dev side. An
  improvement chosen by looking at the exam is no longer measured by it.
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
| calls a current text outdated | the answer says a text is "before the amendments" although it relied on no amended article (lower is better) |
| tokens per answer, seconds per answer | the cost |

- **A page sits next to the run** (`data/evaluation/runs/<run>.html`) with every question:
  the answer, what a correct answer has to say, and what the search found, with the right
  articles marked. Questions with a failed check come first. This is where to read *why* a
  number is what it is.

The tables are shown by language and by kind, so a weakness shows up where it is: for
example a recall that is high in English and low in Egyptian Arabic is a search problem, not
an answering problem.

## The judge

None of the checks above can decide whether an answer *says* the right thing: an answer can
cite the right article and still be wrong. That needs a reader. The judge is a model used as
that reader. For each saved answer it is given the question, the articles a correct answer
must rely on, what a correct answer has to say, and the other articles the answer relies on,
and it grades the answer "right", "partly" or "wrong" with one sentence saying why.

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
  checks. They are not part of "every check passed": that stays a matter of what can be
  checked without a model.

Measured on the tuning side (`2026-12-28-1737-dev`), the judge grades 95% of the answers
right, 4% partly and 1% wrong. In English 100% are right, in formal Arabic 94% and in
Egyptian Arabic 92%. The "partly" grades are answers that had two things to say and said one.

**These grades have not been checked against labels made by hand.** The page and `--check`
are there for it, but no labels were made. What was done instead is weaker: every answer the
judge did not grade right (5), and a random 12 of those it did, were read in full against
what a correct answer has to say. The 12 were all right, so the judge was not lenient there.
Of the 5, two grades were fair and three were stricter than a reader would be; in one of them
the expected answer asks for more than the question does. The judge's "right" can therefore
be read as reliable on this run, and its "partly" with some doubt.

## The baseline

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

The three languages score the same (83%, 86%, 83%): a question in Egyptian Arabic does as
well as one in English. By kind, questions with a number in the answer and questions the law
does not answer both pass 100%.

Of the 17 questions that failed, 11 were about the Constitution, 3 could not find the article
with a notice period, and 3 could not find the article that repealed the old labour law.

## Improve, one change at a time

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
say. None was wrong. But three ended with "this is the version before the amendments"
although the article they relied on is the current one: with an amended article among the
twelve given, the model added the sentence even when it had not used that article. That is
now a check, so under the checks as they are, that run passes 95%, and the instruction was
tightened. The next run, with the tightened instruction, passes 98% under every check. This is
what the checks cannot replace: a number only shows what it was told to look for.

The two questions of the tuning side that still fail are search misses on questions in
Egyptian Arabic: the article on the notice period sits around the 29th place, and the
article that repealed the old labour law is not in the top 60.

## The final measurement: the exam side

The exam side, 51 questions, each answered once after the last change
(`data/evaluation/runs/2026-12-28-1846-exam.jsonl`):

| Check | Exam side | Tuning side, same checks |
| --- | --- | --- |
| every check passed | 96% | 98% |
| answer found when the law has it | 100% | 100% |
| said the law has no answer, when it has none | 100% | 100% |
| right article in the search (recall@k) | 100% | 99% |
| every right article in the search | 100% | 98% |
| first right article high in the list (MRR) | 0.87 | 0.77 |
| every right article cited | 95% | 98% |
| article of a law not in force, cited | 0% | 2% |
| answer in the letters of its language | 100% | 100% |
| calls a current text outdated | 0% | 0% |
| graded right by the judge | 94% | 95% |
| tokens and seconds per answer | 2,877 and 3.1 | 2,890 |

By language: English 94%, formal Arabic 94%, Egyptian Arabic 100%. By kind, every kind
passes 100% except the questions about which law applied on a date.

**What the two misses are.** The same question in English and in formal Arabic: which labour
law applies in 2026, and which law it replaced. Both answers are correct and cite Article 12
of the issuing law, the one that repeals the old law. What they leave out is Article 13, which
gives the date the new law took effect. The Egyptian Arabic answer named both and passed. So
the exam side shows a complete search and two incomplete citations, and nothing was changed
after reading them.

**The judge on the exam side.** It grades 48 of the 51 answers right (94%), three partly (6%)
and none wrong. The three are the two above and one more: the question about the largest wage
deduction as a disciplinary penalty for one violation, whose answer gives that limit (five
days of the basic wage, Article 143) and not the limit for a month. In each of the three, the
expected answer asks for more than the question does; none of them says something wrong. By
language: English 88% right, formal Arabic 94%, Egyptian Arabic 100%.

As on the tuning side, these grades were not checked against labels made by hand. What was
done instead is that the three answers not graded right, and a random 8 of those graded
right, were read in full against what a correct answer has to say. None was wrong.
