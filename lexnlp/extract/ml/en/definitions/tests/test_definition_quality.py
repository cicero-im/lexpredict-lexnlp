"""Precision and recall of the definition model on contracts it was not trained on.

``definition_terms.json`` holds the sentences of five contracts in ``test_data``
with the span of each term that the sentence defines, labelled by hand. Six
sentences where that is debatable were left out.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy
import pytest
from sklearn.linear_model import LogisticRegression

import lexnlp
from lexnlp.extract.ml.en.definitions.definition_term_detector import DefinitionTermDetector
from lexnlp.extract.ml.en.definitions.layered_definition_detector import LayeredDefinitionDetector

PACKAGE = Path(lexnlp.__file__).parent
LABELS = PACKAGE.parent / "test_data" / "model_quality" / "definition_terms.json"


@pytest.fixture(scope="module")
def detector() -> LayeredDefinitionDetector:
    layered = LayeredDefinitionDetector()
    layered.load_compressed(str(PACKAGE / "extract/ml/en/data/definition_model_layered.skops.zip"))
    return layered


def test_terms_found_in_unseen_contracts(detector: LayeredDefinitionDetector) -> None:
    """Some sentences are long enough to have raised ``OverflowError`` with numpy 2."""
    found = correct = labelled = 0
    for case in json.loads(LABELS.read_text(encoding="utf-8")):
        missing = [tuple(term) for term in case["terms"]]
        labelled += len(missing)
        for start, end in detector.model_term.predict_text(case["text"], join_settings=detector.term_join_sets):
            found += 1
            match = next((term for term in missing if start < term[1] and term[0] < end), None)
            if match:
                missing.remove(match)
                correct += 1
    precision, recall = correct / found, correct / labelled
    assert precision >= 0.60
    assert recall >= 0.75
    assert 2 * precision * recall / (precision + recall) >= 0.67


def test_long_sentences_do_not_overflow(detector: LayeredDefinitionDetector) -> None:
    cases = json.loads(LABELS.read_text(encoding="utf-8"))
    longest = max((case["text"] for case in cases if case["terms"]), key=len)
    assert detector.get_annotations(longest)


def test_other_classifiers_predict_as_usual() -> None:
    rows = numpy.array([[0.0], [1.0], [2.0], [3.0]])
    model = LogisticRegression().fit(rows, [0, 0, 1, 1])
    term_detector = DefinitionTermDetector()
    term_detector.model = type("Wrapper", (), {"model": model})()
    numpy.testing.assert_array_equal(term_detector.predict_classes(rows), model.predict(rows))
