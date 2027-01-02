"""Tests for :mod:`lexnlp.nlp.en.segments.section_features`."""

from __future__ import annotations

import pytest

from lexnlp.nlp.en.segments.section_features import (
    build_section_features,
    find_lines_that_cannot_start_a_section,
    find_lines_that_must_start_a_section,
    parse_marker,
    roman_value,
)
from lexnlp.nlp.en.segments.sections import get_sections


@pytest.mark.parametrize(
    ("line", "style", "parent", "value"),
    [
        ("4. Term", "1.", "", 4),
        ("4.1 Rent", "1.1", "4", 1),
        ("4.1.2 Late rent", "1.1.1", "4.1", 2),
        ("(a) the tenant", "(a)", "", 1),
        ("(iii) the landlord", "(i)", "", 3),
        ("2) the guarantor", "(1)", "", 2),
        ("ARTICLE IV", "article", "", 4),
        ("Section 3.01 Fees", "section.", "3", 1),
        ("EXHIBIT \u201cB\u201d", "attachment", "exhibit", 2),
    ],
)
def test_marker(line, style, parent, value) -> None:
    assert parse_marker(line)[:3] == (style, parent, value)


@pytest.mark.parametrize("line", ["", "The term is one year.", "$4.50 per unit", "WHEREAS, the parties"])
def test_no_marker(line) -> None:
    assert parse_marker(line) is None


@pytest.mark.parametrize(("numeral", "value"), [("IV", 4), ("xii", 12), ("XL", 40), ("", None), ("ab", None)])
def test_roman_value(numeral, value) -> None:
    assert roman_value(numeral) == value


def test_a_wrapped_reference_does_not_cut_the_count_short() -> None:
    lines = ["Section 1. Rent", "as said in", "Section 7 of the lease", "Section 2. Term", "Section 3. Notices"]
    features = build_section_features(lines)
    assert features["run_length"].tolist() == [3, 0, 1, 3, 3]


def test_lines_that_cannot_start_a_section() -> None:
    lines = [
        "1. Term ........ 3",
        "2. A title so long that it needs",
        "a second line ........ 12",
        "1. Term",
        "1.1 Start",
        "1.1.1 Early start",
        "The fee is due ....",
    ]
    assert find_lines_that_cannot_start_a_section(lines).tolist() == [True, True, False, False, False, True, False]


def test_lines_that_must_start_a_section() -> None:
    lines = [
        "SECTION 1. Loans ........ 1",
        "1.01 Amounts ........ 1",
        "",
        "SECTION 1. Loans",
        "1.01 Amounts. As agreed in",
        "Section 2 of the note.",
        "",
        "ARTICLE II",
        "2.01 Fees",
        "",
        "Section 3 above applies.",
        "3.01 Notices",
    ]
    assert find_lines_that_must_start_a_section(lines).nonzero()[0].tolist() == [3, 7]


@pytest.mark.parametrize("lines", [[], [""], ["1. Term"], ["", "", ""]])
def test_short_documents(lines) -> None:
    assert len(build_section_features(lines)) == len(lines)
    assert len(find_lines_that_cannot_start_a_section(lines)) == len(lines)
    assert len(find_lines_that_must_start_a_section(lines)) == len(lines)
    list(get_sections("\n".join(lines), safe_failure=False))


def test_contents_list_gives_no_sections() -> None:
    titles = ["Term", "Rent", "Repairs", "Insurance", "Default", "Notices"]
    contents = [f"{i}. {title} ............ {i + 1}" for i, title in enumerate(titles, 1)]
    text = "The landlord and the tenant shall do what this lease says about it."
    body = [line for i, title in enumerate(titles, 1) for line in ("", f"{i}. {title}. The parties agree.", text, text)]
    found = list(get_sections("\n".join(["LEASE", "", *contents, *body]), safe_failure=False))
    assert [section.split(".")[0] for section in found[1:]] == [str(i) for i in range(1, 7)]
