# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

from maskrt import dataset, pipeline, report
from maskrt.masking import mask
from maskrt.ner import split_at_newlines
from maskrt.rules import detect_rules, iban_checksum_ok


def found(text: str) -> list[tuple[str, str]]:
    return [(d.type, text[d.start : d.end]) for d in detect_rules(text)]


def test_structured_formats() -> None:
    text = (
        "Mail an t.brandl@firma.example, Tel. +49 160 0731 4482 oder (0421) 0 55 61 23, "
        "IBAN DE91 9999 0001 0648 4898 90, Kundennummer KD-2093-118, geb. 17.06.1989, "
        "Quittenweg 7, 34121 Kassel."
    )
    assert found(text) == [
        ("EMAIL", "t.brandl@firma.example"),
        ("PHONE", "+49 160 0731 4482"),
        ("PHONE", "(0421) 0 55 61 23"),
        ("IBAN", "DE91 9999 0001 0648 4898 90"),
        ("CUSTOMER_ID", "KD-2093-118"),
        ("DATE_OF_BIRTH", "17.06.1989"),
        ("ADDRESS", "Quittenweg 7, 34121 Kassel"),
    ]


def test_a_title_introduces_the_name_and_not_the_ordinary_word() -> None:
    text = (
        "Herr Bauer fragt, ob der Bauer vom Gut liefert. "
        "Frau Sommer plant die Messe im Sommer. "
        "Dear Ms Achterberg, Herr Petrović schreibt."
    )
    people = [value for kind, value in found(text) if kind == "PERSON"]
    assert people == ["Bauer", "Sommer", "Achterberg", "Petrović"]


def test_consecutive_titles_are_consumed_before_the_name() -> None:
    assert found("Herr Dr. Müller kommt.") == [("PERSON", "Müller")]
    assert found("Dr. Müller kommt.") == [("PERSON", "Müller")]
    assert found("Frau Prof. Dr. Anna Schmidt kommt.") == [("PERSON", "Anna Schmidt")]


def test_title_names_do_not_cross_line_breaks() -> None:
    assert found("Herr Müller\nAnna Schmidt") == [("PERSON", "Müller")]
    text = "Herr Müller\nFrau Anna Schmidt"
    assert found(text) == [("PERSON", "Müller"), ("PERSON", "Anna Schmidt")]
    masked = mask(text, detect_rules(text))
    assert masked.masked == "Herr [PERSON_1]\nFrau [PERSON_2]"
    assert masked.mapping == {"[PERSON_1]": "Müller", "[PERSON_2]": "Anna Schmidt"}


def test_name_before_parenthetical_birth_date_is_masked() -> None:
    text = (
        "New starters in December:\n"
        "- Isla McKenzie (DOB 1999-04-12), marketing intern\n"
        "- Arjun Mehta (DOB 1994-10-03), backend developer, starts 1 Dec 2026\n"
        "Laptops (asset tags 7781 and 7782) are ordered."
    )
    assert found(text) == [
        ("PERSON", "Isla McKenzie"),
        ("DATE_OF_BIRTH", "1999-04-12"),
        ("PERSON", "Arjun Mehta"),
        ("DATE_OF_BIRTH", "1994-10-03"),
    ]
    masked = mask(text, detect_rules(text))
    assert "Isla McKenzie" not in masked.masked
    assert "Arjun Mehta" not in masked.masked
    assert "[PERSON_1] (DOB [DATE_OF_BIRTH_1])" in masked.masked
    assert "[PERSON_2] (DOB [DATE_OF_BIRTH_2])" in masked.masked


def test_parenthetical_birth_date_rule_handles_german_titles_and_non_matches() -> None:
    assert found("- Emma Sauer (* 04.07.2001), Werkstudentin") == [
        ("PERSON", "Emma Sauer"),
        ("DATE_OF_BIRTH", "04.07.2001"),
    ]
    assert found("Frau Emma Sauer (geb. 04.07.2001)") == [
        ("PERSON", "Emma Sauer"),
        ("DATE_OF_BIRTH", "04.07.2001"),
    ]
    assert found("Isla McKenzie (asset tag 7781)") == []
    assert found("Isla McKenzie\n(DOB 1999-04-12)") == [("DATE_OF_BIRTH", "1999-04-12")]
    assert found("22301 Hamburg, geb. 11.11.1990") == [("DATE_OF_BIRTH", "11.11.1990")]


def test_title_names_in_the_corpus_lie_inside_labelled_people() -> None:
    published_leaks_now_covered = {
        ("de-04", "Sommer"),
        ("de-09", "Nguyen"),
        ("de-17", "Bauer"),
        ("de-18", "Petrović"),
        ("en-17", "Isla McKenzie"),
        ("en-20", "Achterberg"),
    }
    covered: set[tuple[str, str]] = set()
    for doc in dataset.load_documents():
        people = [span for span in doc.spans if span.type == "PERSON"]
        detections = [det for det in detect_rules(doc.text) if det.type == "PERSON"]
        for det in detections:
            owners = [span for span in people if span.start <= det.start and det.end <= span.end]
            assert owners, (doc.id, doc.text[det.start : det.end])
        for span in people:
            if any(det.start <= span.start and span.end <= det.end for det in detections):
                covered.add((doc.id, span.text))
    assert published_leaks_now_covered <= covered
    assert ("en-17", "Arjun Mehta") in covered


def test_english_formats() -> None:
    text = "Ship to 1847 Maple Ridge Drive, Columbus, OH 43215, call (614) 555-0142, DOB 1999-04-12."
    assert found(text) == [
        ("ADDRESS", "1847 Maple Ridge Drive, Columbus, OH 43215"),
        ("PHONE", "(614) 555-0142"),
        ("DATE_OF_BIRTH", "1999-04-12"),
    ]


def test_numbers_that_are_not_personal_data() -> None:
    text = (
        "Rechnung 2026-0815 über 1.120,00 EUR, Termin am 01.12.2026, Version 7.4.2, ISO 27001, "
        "Tickets 88213 bis 88240, Art.-Nr. 310-22, 19 % USt., Raum 2.14."
    )
    assert found(text) == []


def test_a_date_is_a_date_of_birth_only_with_a_birth_word_before_it() -> None:
    assert found("Start am 01.12.2026.") == []
    assert found("Geburtsdatum laut Akte: 17.06.1989") == [("DATE_OF_BIRTH", "17.06.1989")]
    assert found("born 9 February 1979") == [("DATE_OF_BIRTH", "9 February 1979")]


def test_iban_checksum() -> None:
    assert iban_checksum_ok("DE54 9999 0001 0648 4898 90")
    assert not iban_checksum_ok("DE91 9999 0001 0648 4898 90")


def test_ner_entities_are_cut_at_line_breaks() -> None:
    text = "Present: Grace Baker\n- Will will mark"
    start = text.index("Grace")
    end = text.index("Will") + 4
    assert [text[s:e] for s, e in split_at_newlines(start, end, text)] == ["Grace Baker", "Will"]


def test_annotated_source_parses_into_offsets() -> None:
    docs = dataset.parse_annotated(
        "# comment\n=== x-1 | de | chat\nHallo [[PERSON#k:Martin Koch]], Herr [[PERSON#k:Koch]].\n"
    )
    assert len(docs) == 1
    d = docs[0]
    assert d.text == "Hallo Martin Koch, Herr Koch."
    assert [(d.text[s.start : s.end], s.entity) for s in d.spans] == [("Martin Koch", "PERSON:k"), ("Koch", "PERSON:k")]


def test_test_set_matches_manifest_and_offsets() -> None:
    assert dataset.check_manifest() == []
    docs = dataset.load_documents()  # raises if a span does not match its text
    assert len(docs) == len(dataset.parse_annotated(dataset.ANNOTATED.read_text(encoding="utf-8")))
    assert {d.lang for d in docs} == {"de", "en"}


def test_no_iban_in_the_test_set_validates() -> None:
    ibans = [s.text for d in dataset.load_documents() for s in d.spans if s.type == "IBAN"]
    assert ibans and not any(iban_checksum_ok(i) for i in ibans)


def test_test_set_uses_only_reserved_mail_domains() -> None:
    mails = [s.text for d in dataset.load_documents() for s in d.spans if s.type == "EMAIL"]
    assert mails and all(m.rsplit(".", 1)[1] in {"example", "com", "org", "net"} for m in mails)
    assert all(m.endswith((".example", "@example.com", "@example.org", "@example.net")) for m in mails)


def test_report_renders_committed_results() -> None:
    det_md = report.detection_tables(pipeline.RESULTS)
    rt_md = report.roundtrip_tables(pipeline.RESULTS)
    assert "### Leakage" in det_md and "| combined |" in det_md
    assert "### Placeholders in the model's answers" in rt_md and "| instructed |" in rt_md
