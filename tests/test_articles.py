from egyptian_law_rag.articles import clean_wikitext, split_articles

# Same styles as the real pages: article headings, ordinal words then
# Arabic-Indic digits, a template to unwrap, a reference, links and a stop heading.
HEADING_STYLE = """
{{قانون| |العنوان الشائع=قانون العمل |رقم=14 |سنة=2025 |}}
'''بدء العمل:''' من أول الشهر التالي لانقضاء تسعين يومًا
== نص القانون ==
باسم الشعب رئيس الجمهورية قرر مجلس الشعب القانون الآتى نصه، وقد أصدرناه،
= الكتاب الأول: التعاريف والأحكام العامة =
== الباب الأول: التعاريف ==
=== المادة الأولى ===
يعمل بأحكام هذا القانون.
=== المادة الثانية ===
تسري أحكامه ''من''<ref>خارج النطاق</ref> على [https://example.com العمال] '''دون''' غيرهم.
== الباب الثاني: الأحكام العامة ==
=== المادة ٣ ===
يُعتبر {{حن|الأجر كل ما يحصل عليه العامل لقاء عمله.}}
==== المادة ٤ (ملغاة) ====
نص قديم.
== المراجع ==
* [https://example.org/source المصدر]
[[تصنيف:قوانين عام 2025]]
"""

# An issuing law of two articles, then the code itself numbered from 1 again,
# then ministerial decrees that must be kept out of the law.
INLINE_STYLE = """
'''قانون العمل قانون رقم 12 لسنة 2003'''
باسم الشعب رئيس الجمهورية
; المادة الأولى:
يعمل بأحكام قانون العمل المرافق.
; المادة الثانية:
تظل الأحكام الخاصة ببعض فئات العمال سارية.
== التعاريف ==
; مادة 1:
{{حن|في تطبيق أحكام هذا القانون، العامل: كل شخص طبيعي يعمل لقاء أجر.}}
; مادة 2:
تعتبر السنة 365 يوما.
المادة السابعة تسري على غيرها.
; مادة 3) تكون مدة الأجازة السنوية 21 يوما.
; مادة 47:
تسرى على غيرها.
== قرارات الوزير ==
قرار رقم (116) لسنة 2003
; مادة 1:
يصدر هذا القرار.
== المصدر ==
"""

# Markers on their own line, numbers in brackets, a multi-line header template
# and the title of a part written on the line after its heading.
PARENTHESISED_STYLE = """{{ترويسة
 | عنوان = قانون 148 لسنة 2019
}}
المادة الأولى
يعمل فيما يتعلق بنظام التأمينات الاجتماعية والمعاشات بأحكام القانون المرافق.
(المادة السابعة)
ينشر هذا القانون في الجريدة الرسمية، ويعمل به إعتباراً من 1/1/2020.
'''<big>مواد القانون</big>'''
== الباب الأول ==
التغطية التأمينية والتعاريف
مادة (1)
تسري أحكام هذا القانون على أصحاب الأعمال.
مادة (170)
يعاد النظر في قيمة الغرامات.
[[تصنيف:قوانين مصر]]
"""


def test_heading_style_law_is_split_into_articles():
    parsed = split_articles(HEADING_STYLE)
    assert [article.number for article in parsed.articles] == [1, 2, 3, 4]
    assert {article.part for article in parsed.articles} == {"main"}
    assert parsed.problems == []


def test_headings_above_an_article_become_its_context():
    parsed = split_articles(HEADING_STYLE)
    assert parsed.articles[0].context == [
        "الكتاب الأول: التعاريف والأحكام العامة",
        "الباب الأول: التعاريف",
    ]
    assert parsed.articles[2].context[-1] == "الباب الثاني: الأحكام العامة"


def test_wiki_markup_is_removed_but_wrapped_text_is_kept():
    parsed = split_articles(HEADING_STYLE)
    second, third = parsed.articles[1], parsed.articles[2]
    assert second.text == "تسري أحكامه من على العمال دون غيرهم."
    assert third.text == "يعتبر الأجر كل ما يحصل عليه العامل لقاء عمله."
    assert third.label == "٣"


def test_annotation_next_to_the_number_is_kept():
    parsed = split_articles(HEADING_STYLE)
    assert parsed.articles[3].note == "(ملغاة)"


def test_parsing_stops_at_the_references():
    parsed = split_articles(HEADING_STYLE)
    assert parsed.stopped_at == "المراجع"
    assert "باسم الشعب" in parsed.preamble
    assert "{{" not in parsed.preamble


def test_issuing_law_and_code_are_kept_apart():
    parsed = split_articles(INLINE_STYLE, stop_at="^قرارات الوزير$")
    assert [(article.part, article.number) for article in parsed.articles] == [
        ("issuance", 1),
        ("issuance", 2),
        ("annexed", 1),
        ("annexed", 2),
        # text follows the number on the same line, but it continues the numbering
        ("annexed", 3),
        ("annexed", 47),
    ]


def test_gap_in_the_numbering_and_the_stop_heading_are_reported():
    parsed = split_articles(INLINE_STYLE, stop_at="^قرارات الوزير$")
    assert parsed.stopped_at == "قرارات الوزير"
    assert parsed.problems == ["annexed: missing articles 4-46"]


def test_text_before_the_first_article_is_not_lost_or_misattributed():
    parsed = split_articles(INLINE_STYLE, stop_at="^قرارات الوزير$")
    first_code_article = parsed.articles[2]
    assert first_code_article.text.startswith("في تطبيق أحكام هذا القانون")
    assert first_code_article.context == ["التعاريف"]
    assert parsed.articles[3].text.endswith("المادة السابعة تسري على غيرها.")


def test_parenthesised_markers_and_part_titles():
    parsed = split_articles(PARENTHESISED_STYLE)
    assert [(article.part, article.number) for article in parsed.articles] == [
        ("issuance", 1),
        ("issuance", 7),
        ("annexed", 1),
        ("annexed", 170),
    ]
    assert parsed.articles[2].context == ["الباب الأول: التغطية التأمينية والتعاريف"]
    # Light normalisation drops the tanwin but keeps the hamza below the alef.
    assert parsed.articles[1].text == (
        "ينشر هذا القانون في الجريدة الرسمية، ويعمل به إعتبارا من 1/1/2020."
    )
    assert parsed.preamble == ""
    assert parsed.problems == [
        "issuance: missing articles 2-6",
        "annexed: missing articles 2-169",
    ]


def test_repeated_article_number_is_reported():
    parsed = split_articles("=== المادة 1 ===\nأ.\n=== المادة 2 ===\nب.\n=== المادة 2 ===\nج.")
    assert [article.number for article in parsed.articles] == [1, 2, 2]
    assert any("article 2 appears more than once" in problem for problem in parsed.problems)


def test_clean_wikitext_keeps_link_labels():
    assert clean_wikitext("أحكام [[قانون العمل|القانون]]") == "أحكام القانون"


# What an official PDF looks like once extracted: no "= =", markers wrapped in
# brackets, and chapter titles as short ordinary lines with their title underneath.
PDF_STYLE = """قانون رقم 14 لسنة 2025
بإصدار قانون العمل
باسم الشعب رئيس الجمهورية
( المادة الأولى )
يعمل بأحكام هذا القانون والقانون المرافق فى شأن العمل.
( المادة الثانية )
يستمر صندوق تمويل التدريب والتأهيل.
قانون العمل
الكتاب الأول
التعاريف والأحكام العامة
الباب الأول
التعاريف
مادة (1) :
يقصد في تطبيق أحكام هذا القانون بالكلمات الآتية المعاني المبينة قرين كل منها:
1- العامل : كل شخص طبيعى يعمل لقاء أجر
مادة (2)
تعتبر السنة 365 يوما والشهر ثلاثين يوما.
الفصل فى النزاع
الباب الثاني
الأحكام العامة
مادة (3) :
يعتبر هذا القانون هو القانون العام.
مادة (298)
آخر مادة.
"""


def test_pdf_style_law_is_split_like_a_wikisource_law():
    parsed = split_articles(PDF_STYLE)
    assert [(article.part, article.number) for article in parsed.articles] == [
        ("issuance", 1),
        ("issuance", 2),
        ("annexed", 1),
        ("annexed", 2),
        ("annexed", 3),
        ("annexed", 298),
    ]
    assert parsed.problems == ["annexed: missing articles 4-297"]


def test_chapter_titles_written_as_plain_lines_become_context():
    parsed = split_articles(PDF_STYLE)
    first_code_article = parsed.articles[2]
    assert first_code_article.text.startswith("يقصد في تطبيق")
    assert first_code_article.context == [
        "الكتاب الأول: التعاريف والأحكام العامة",
        "الباب الأول: التعاريف",
    ]
    assert parsed.articles[4].context[-1] == "الباب الثاني: الأحكام العامة"


def test_a_sentence_starting_with_a_structural_word_is_not_a_chapter_title():
    parsed = split_articles(PDF_STYLE)
    # "الفصل فى النزاع" starts like a chapter title, but "فى" is not an ordinal.
    assert parsed.articles[3].text.endswith("الفصل فى النزاع")


# In a PDF every visual line is a line, so a wrapped sentence can begin with
# "المادة (143) من هذا القانون" and look exactly like a marker.
WRAPPED_REFERENCES = """( المادة الأولى )
يعمل بأحكام هذا القانون.
مادة (1) :
مع مراعاة نص
المادة (1) من هذا القانون .
مادة (150) :
أحكام عامة.
وفقا لأحكام
المادة (202) من هذا القانون .
مادة (200) :
اتفاقية العمل.
مادة (201) :
لغة الاتفاقية.
مادة (202) :
المفاوضة الجماعية.
"""


def test_wrapped_sentences_that_look_like_markers_are_not_articles():
    parsed = split_articles(WRAPPED_REFERENCES)
    assert [(article.part, article.number) for article in parsed.articles] == [
        ("issuance", 1),
        ("annexed", 1),
        ("annexed", 150),
        ("annexed", 200),
        ("annexed", 201),
        ("annexed", 202),
    ]
    # The wrapped sentences stay inside the articles they belong to, word for word.
    assert parsed.articles[1].text == "مع مراعاة نص المادة (1) من هذا القانون ."
    assert parsed.articles[2].text == "أحكام عامة. وفقا لأحكام المادة (202) من هذا القانون ."
    assert any(
        "ignored 2 markers that look like cross-references (lines 5, 9)" in problem
        for problem in parsed.problems
    )
