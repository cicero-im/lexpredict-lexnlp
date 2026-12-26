"""How the typed-annotation helper reports a parser that raises."""

from __future__ import annotations

import pytest

from lexnlp.extract.common.annotations.date_annotation import DateAnnotation
from lexnlp.tests.typed_annotations_tests import TypedAnnotationsTester

SAMPLE = "lexnlp/typed_annotations/es/date/dates.txt"


def _raises_at_once(_text):
    raise LookupError("resource not found")


def _raises_while_iterating(_text):
    yield DateAnnotation(coords=(0, 1), text="x")
    raise LookupError("resource not found")


@pytest.mark.parametrize("parsing_method", [_raises_at_once, _raises_while_iterating])
def test_parser_errors_are_recorded_for_every_case(parsing_method) -> None:
    """Extractors are generators, so most errors surface while iterating. Those
    used to escape and stop the run at the first case."""
    tester = TypedAnnotationsTester()
    tester.test_parser(parsing_method, SAMPLE, DateAnnotation)
    assert len(tester.errors) == len(tester.test_cases)
    assert [error.case_index for error in tester.errors] == list(range(len(tester.test_cases)))
    assert all(isinstance(error.exception, LookupError) for error in tester.errors)
    assert "resource not found" in repr(tester.errors[0])


def test_missing_resource_fails_the_test_and_names_the_error() -> None:
    """A missing resource is a failure, not a skip."""
    with pytest.raises(Exception, match="resource not found"):
        TypedAnnotationsTester().test_and_raise_errors(_raises_while_iterating, SAMPLE, DateAnnotation)
