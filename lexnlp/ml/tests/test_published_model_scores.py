"""The bundled tree models must score like the ones published in LexNLP 2.3.0.

The files in ``test_data/model_quality`` were written by running the 2.3.0
release from PyPI, with the scikit-learn generation it was built for, on
sentences and lines from ``test_data``. scikit-learn 1.3 started to store class
fractions in the leaves of a tree where it used to store counts, so a model
saved before that loads without an error and returns counts as probabilities.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import lexnlp
from lexnlp.extract.ml.en.definitions.layered_definition_detector import LayeredDefinitionDetector
from lexnlp.ml.model_io import _patch_legacy_sklearn_estimator, load_bundled_model

PACKAGE = Path(lexnlp.__file__).parent
DATA = PACKAGE.parent / "test_data" / "model_quality"
MODELS = {
    "page": "nlp/en/segments/page_segmenter.pickle",
    "para": "nlp/en/segments/paragraph_segmenter.pickle",
    "section": "nlp/en/segments/section_segmenter.pickle",
    "title": "nlp/en/segments/title_locator.pickle",
    "de_date": "extract/de/date_model.pickle",
}


@pytest.mark.parametrize("name", MODELS)
def test_scores_match_the_published_model(name: str) -> None:
    with numpy.load(DATA / "lexnlp_2_3_0_scores.npz") as published:
        rows, expected = published[f"{name}_rows"], published[f"{name}_scores"]
    actual = load_bundled_model(PACKAGE / MODELS[name]).predict_proba(rows)
    numpy.testing.assert_allclose(actual, expected, atol=1e-12)


def test_definitions_match_the_published_model() -> None:
    """Includes long sentences, which used to raise ``OverflowError``."""
    detector = LayeredDefinitionDetector()
    detector.load_compressed(str(PACKAGE / "extract/ml/en/data/definition_model_layered.skops.zip"))
    for case in json.loads((DATA / "lexnlp_2_3_0_definitions.json").read_text(encoding="utf-8")):
        found = [
            {"start": item.coords[0], "end": item.coords[1], "name": item.name}
            for item in detector.get_annotations(case["text"])
        ]
        assert found == case["definitions"], case["text"]


def _with_counts(tree_model):
    """Put counts back in the leaves, as scikit-learn stored them before 1.3."""
    tree = tree_model.tree_
    tree.value[...] = tree.value * tree.weighted_n_node_samples[:, None, None]
    return tree_model


@pytest.fixture
def samples():
    return make_classification(n_samples=300, n_features=6, n_informative=4, n_classes=3, random_state=0)


def test_counts_become_fractions(samples) -> None:
    X, y = samples
    model = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    expected = model.predict_proba(X)
    _with_counts(model)
    assert model.predict_proba(X).max() > 1
    _patch_legacy_sklearn_estimator(model)
    numpy.testing.assert_allclose(model.predict_proba(X), expected)


def test_forest_votes_are_weighted_equally(samples) -> None:
    X, y = samples
    model = RandomForestClassifier(n_estimators=7, max_depth=3, random_state=0).fit(X, y)
    expected = model.predict_proba(X)
    for tree in model.estimators_:
        _with_counts(tree)
    _patch_legacy_sklearn_estimator(model)
    numpy.testing.assert_allclose(model.predict_proba(X), expected)


def test_several_outputs_with_different_class_counts(samples) -> None:
    X, y = samples
    model = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, numpy.column_stack([y, y > 0]))
    expected = model.predict_proba(X)
    _patch_legacy_sklearn_estimator(_with_counts(model))
    for actual, wanted in zip(model.predict_proba(X), expected, strict=True):
        numpy.testing.assert_allclose(actual, wanted)


def test_leaves_without_weight_stay_zero(samples) -> None:
    """Training with zero sample weights leaves all-zero counts, not NaN."""
    X, y = samples
    model = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    model.tree_.value[...] = 0.0
    _patch_legacy_sklearn_estimator(model)
    numpy.testing.assert_array_equal(model.predict_proba(X), numpy.zeros((len(X), 3)))


def test_current_models_and_regression_trees_are_left_alone(samples) -> None:
    X, y = samples
    models = [
        DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y),
        DecisionTreeRegressor(max_depth=3, random_state=0).fit(X, y * 10.0),
        GradientBoostingClassifier(n_estimators=3, random_state=0).fit(X, y),
    ]
    before = [model.predict(X) for model in models]
    values = models[0].tree_.value.copy(), models[1].tree_.value.copy()
    _patch_legacy_sklearn_estimator(models)
    numpy.testing.assert_array_equal(models[0].tree_.value, values[0])
    numpy.testing.assert_array_equal(models[1].tree_.value, values[1])
    for model, wanted in zip(models, before, strict=True):
        numpy.testing.assert_array_equal(model.predict(X), wanted)
