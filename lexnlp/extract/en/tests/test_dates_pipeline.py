"""The stages a date candidate goes through, and the reason each one is dropped."""

from __future__ import annotations

import datetime
from types import GeneratorType

import pytest

from lexnlp.extract.common.date_parsing.datefinder import DateFinder
from lexnlp.extract.en.dates import get_raw_dates, iter_date_candidates

BASE = datetime.datetime(2019, 1, 1)


def _candidates(text: str, **kwargs):
    return list(iter_date_candidates(text, base_date=BASE, **kwargs))


def _inject(monkeypatch, text: str, **props) -> None:
    """Make the finder yield exactly one candidate, for shapes plain text rarely produces."""
    keys = ("digits_modifier", "delimiters", "extra_tokens", "months", "digits", "days", "timezones")
    captures = {key: props.get(key, []) for key in keys}
    monkeypatch.setattr(
        DateFinder,
        "extract_date_strings",
        lambda self, _text, strict=False: iter([(text, (0, len(text)), captures)]),
    )


def test_accepted_candidate_carries_its_date_and_span() -> None:
    text = "Dated as of June 1, 2017."
    accepted = [candidate for candidate in _candidates(text) if candidate.accepted]
    assert [candidate.date for candidate in accepted] == [datetime.date(2017, 6, 1)]
    assert accepted[0].rejection is None
    start, end = accepted[0].span
    assert "June 1, 2017" in text[start:end]


def test_time_of_day_is_kept_as_a_datetime() -> None:
    accepted = [candidate.date for candidate in _candidates("June 1, 2017 10:30 AM") if candidate.accepted]
    assert accepted == [datetime.datetime(2017, 6, 1, 10, 30)]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("June July 2017", "several months"),
        ("Section on 6.25", "decimal number"),
    ],
)
def test_rejection_reason_from_plain_text(text, reason) -> None:
    candidates = _candidates(text)
    assert reason in [candidate.rejection for candidate in candidates]
    assert not any(candidate.accepted for candidate in candidates)


@pytest.mark.parametrize(
    ("text", "props", "reason"),
    [
        ("Marquee 2017", {"months": ["Mar"], "extra_tokens": ["quee"], "digits": ["2017"]}, "month is part of a word"),
        ("1st", {"digits_modifier": ["1st"]}, "ordinal without a number"),
        ("Monday", {"days": ["Monday"]}, "weekday without a number"),
        ("12", {"digits": ["12"]}, "too few parts"),
        ("1 10", {"digits": ["1", "10"], "delimiters": [" "]}, "two bare numbers"),
        ("62. June 5", {"digits": ["62", "5"], "months": ["June"]}, "number ends a sentence"),
        ("1/2 3", {"digits": ["1", "2", "3"], "delimiters": ["/"]}, "fraction"),
        ("June 123", {"digits": ["123"], "months": ["June"]}, "impossible number"),
        ("June 0017", {"digits": ["0017"], "months": ["June"]}, "impossible number"),
        ("may", {"months": ["may"]}, "the word may"),
        ("13-2 may", {"digits": ["13", "2"], "months": ["may"], "delimiters": ["-"]}, "the word may"),
        ("June 2017" + " x" * 20, {"digits": ["2017"], "months": ["June"]}, "too long"),
        ("2017, 12", {"digits": ["2017", "12"], "delimiters": [","]}, "numbers only"),
        ("June 5, 2017", {"digits": ["5", "2017"], "months": ["July"]}, "parts do not match the date"),
        ("June 99 2017", {"digits": ["99", "2017"], "months": ["June"]}, "parts do not match the date"),
    ],
)
def test_rejection_reason_from_candidate_parts(monkeypatch, text, props, reason) -> None:
    _inject(monkeypatch, text, **props)
    assert [candidate.rejection for candidate in _candidates("ignored")] == [reason]


def test_unparseable_candidate_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(DateFinder, "parse_date_string", lambda *args, **kwargs: None)
    assert [candidate.rejection for candidate in _candidates("June 5, 2017")] == ["not a date"]


def test_extraction_does_not_change_the_shared_replacements() -> None:
    """English extraction used to add its own tokens to the class-level table,
    which changed how every other DateFinder in the process parsed text."""
    before = dict(DateFinder.REPLACEMENTS)
    assert list(get_raw_dates("Dated as of June 1, 2017", base_date=BASE)) == [datetime.date(2017, 6, 1)]
    assert before == DateFinder.REPLACEMENTS
    assert "of" not in DateFinder.REPLACEMENTS


def test_candidates_are_streamed(monkeypatch) -> None:
    """The first date is available before the rest of the text is examined."""

    def finder(self, _text, strict=False):
        yield "June 5, 2017", (0, 12), {"digits_modifier": [], "delimiters": [","], "extra_tokens": [],
                                        "months": ["June"], "digits": ["5", "2017"], "days": [], "timezones": []}  # fmt: skip
        raise AssertionError("read past the first candidate")

    monkeypatch.setattr(DateFinder, "extract_date_strings", finder)
    dates = get_raw_dates("ignored", base_date=BASE)
    assert isinstance(dates, GeneratorType)
    assert next(dates) == datetime.date(2017, 6, 5)
