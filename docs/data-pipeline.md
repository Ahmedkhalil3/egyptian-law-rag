# The data pipeline

There is no complete, free, machine-readable collection of Egyptian laws. The texts were
collected from two kinds of source, and the pipeline checks both.

- **`laws.toml`** is the registry. It lists every law with its number, year, section, status,
  dates, and where its text comes from. Covering one more law means adding one block there.
- **Wikisource** pages give clean text but are volunteer transcriptions, of uneven quality.
- **Official PDFs** are authoritative, but their text layers are messy. The PDF loader
  (using `pypdfium2`) drops the running header from every page, puts list numbers back in
  order ("1-" not "-1"), and rejoins words that the printed line stretched apart
  ("وفق ا" becomes "وفقا").
- **The splitter** turns a law into numbered articles. It handles articles written as headings
  or as line starts, numbers written with Arabic-Indic digits or as words
  ("المادة الحادية عشرة"), a short issuing law followed by the code it enacts (which numbers
  its articles from 1 again), and sentences in PDFs that happen to start a line with
  "المادة (143) من هذا القانون".
- **The ingest command** writes the articles of each law to a file of its own under
  `data/processed/laws/`, then joins them into `data/processed/articles.jsonl` and prints a
  quality report: missing articles, repeated or out-of-order numbers, a parsed count that
  differs from the official count, and articles that contain an ellipsis (a sign the text was
  shortened). `--law LAW` builds that law again and leaves the others as they are.

```bash
uv run python -m egyptian_law_rag.ingest                        # every law
uv run python -m egyptian_law_rag.ingest --law labour-14-2025   # one law again
uv run python -m egyptian_law_rag.ingest --refresh              # download the sources again
```

Downloaded sources are cached under `data/raw/` and are not committed. Each parsed article
records where it came from (a Wikisource revision id or the SHA-256 of the PDF), so the
dataset can be reproduced.

## Law statuses

| Status | Meaning | What the system does |
| --- | --- | --- |
| `in_force` | the current law | answers from it |
| `repealed` | taken out of force by a later law | keeps it so that an old rule can be told apart from the current one; never presents it as the law in force |
| `superseded` | replaced by a later text | the same |
| `amended` | in force, but this text is the version before later amendments | answers from it, and says once that the text is older than the amendments |

The status is part of what the index stores. An early bug: the index judged itself up to
date from the articles' ids and texts alone, so a corrected status never reached it. The
index now compares everything it stores.

## Current state of the data

| Law | Source | Articles parsed | Official count | Reported problems |
| --- | --- | --- | --- | --- |
| Labour Law 14/2025 | Official PDF (Ministry of Finance) | 13 + 298 | 298 | at least two words left split by the print layout ("كا ملة" in Article 124, "كت ابة" in Article 156) |
| Constitution 2014 | Wikisource | 247 | 247 | the text is from before the 2019 amendments, so the law is marked "amended" |
| Social Insurance 148/2019 | Wikisource | 7 + 169 | 170 | article 20 is missing from the page |
| Labour Law 12/2003 | Wikisource | 8 + 224 | 262 | unreliable: stops at 257, 33 numbers missing before that, at least one number wrong |

The first number for a law with two parts is the issuing law; the second is the code itself.
In all: 966 articles.

Finding these problems was the point of the quality report. The Wikisource page for Labour
Law 14/2025 turned out to be a shortened rewrite (64 of its articles contained ellipses), so
that law was switched to the official PDF. The old Labour Law should be replaced with an
official text (read by OCR) before it is relied on.

## Sources and licensing

- [Arabic Wikisource](https://ar.wikisource.org/wiki/تصنيف:قوانين_مصر): transcriptions of the
  Constitution of 2014, Labour Law 12/2003 and the Social Insurance Law 148/2019, by its
  contributors under CC BY-SA 4.0. Each article keeps the revision id it was read from.
- [Ministry of Finance](https://media.mof.gov.eg/mof-prd/qanwn_aleml_2025_14_f8e36d8b4f.pdf):
  Labour Law 14/2025 as printed in the Official Gazette, issue 18 of 3 May 2025. The dataset
  keeps the SHA-256 of the file.

The texts of laws are official documents (Article 141 of the Intellectual Property Law
82/2002 keeps them outside copyright). The Wikisource pages name a contact for automated
readers in the request, as Wikisource asks.
