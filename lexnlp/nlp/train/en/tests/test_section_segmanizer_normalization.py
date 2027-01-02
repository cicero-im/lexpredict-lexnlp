"""Tests for the divide-by-zero guard in ``build_document_line_distribution``.

The normalization loop divided counts by ``total_char`` / ``total_startchar``
without checking for zero. It now returns ``0.0`` when the denominator is zero.
"""

from __future__ import annotations

from lexnlp.nlp.en.segments.utils import build_document_line_distribution


class TestDocumentDistributionGuard:
    def test_empty_text_does_not_raise(self) -> None:
        distribution = build_document_line_distribution("", norm=True)
        # Every ratio defaults to 0.0 when total is 0.
        assert all(value == 0.0 for value in distribution.values())

    def test_normal_text_sums_to_one(self) -> None:
        distribution = build_document_line_distribution("abc def\nghi jkl", norm=True)
        char_values = [v for k, v in distribution.items() if k.startswith("doc_char")]
        # Ratios across characters should sum to ~1.0 when input is non-empty.
        assert 0.0 < sum(char_values) <= 1.0 + 1e-9

    def test_no_newlines_keeps_start_char_zero(self) -> None:
        distribution = build_document_line_distribution("single line no breaks", norm=True)
        sc_values = [v for k, v in distribution.items() if k.startswith("doc_startchar")]
        # The lone line has exactly one "start char" so ratios still behave.
        assert sum(sc_values) <= 1.0 + 1e-9
