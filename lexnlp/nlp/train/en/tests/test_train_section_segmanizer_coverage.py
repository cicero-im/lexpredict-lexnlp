"""Coverage tests for SectionSegmentizerTrainManager.

Targets ``lexnlp/nlp/train/en/train_section_segmanizer.py``: feature building,
the sklearn training helpers, model dumping and the document-distribution /
section-break feature helpers. Heavy I/O (sample repository downloads) is
mocked; all feature math and sklearn fitting run for real.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pandas
import pytest

import lexnlp
from lexnlp.ml.model_io import PACKAGED_EXTRA_TRUSTED, load_bundled_model
from lexnlp.nlp.en.segments import sections
from lexnlp.nlp.en.segments.sections import build_section_break_features
from lexnlp.nlp.train.en import train_section_segmanizer as seg_module
from lexnlp.nlp.train.en.train_section_segmanizer import SECTION_BREAK_POSITIONS, SectionSegmentizerTrainManager


def _tiny_frame() -> pandas.DataFrame:
    return pandas.DataFrame(
        [
            {"f0": 0.0, "f1": 1.0},
            {"f0": 1.0, "f1": 0.0},
            {"f0": 0.2, "f1": 0.8},
            {"f0": 0.9, "f1": 0.1},
        ]
    )


class TestInit:
    def test_defaults(self) -> None:
        manager = SectionSegmentizerTrainManager()
        assert manager.line_window_pre == 3
        assert manager.line_window_post == 3
        assert manager.feature_data == []
        assert manager.target_data == []
        assert manager.feature_df is None


class TestBuildFeatures:
    def test_builds_rows_targets_and_frame(self, tmp_path, monkeypatch) -> None:
        doc = tmp_path / "doc.txt"
        doc.write_text("Section 1\nbody\nSection 2\ntail\nmore\nend\n", encoding="utf-8")

        def fake_ensure(positions, target_path, mapping):
            assert target_path == "target"
            return {str(doc): [0, 2]}

        monkeypatch.setattr(seg_module, "ensure_documents_in_folder", fake_ensure)
        manager = SectionSegmentizerTrainManager()
        manager.build_features("repo", "target")
        assert len(manager.feature_data) == 6
        assert manager.target_data == [1, 0, 1, 0, 0, 0]
        assert manager.feature_df is not None
        assert manager.feature_df.shape[0] == 6
        # Lines near a document edge have a narrower window, so no single row has
        # every column; the frame holds the union and marks the gaps with -1.
        assert set(manager.feature_df.columns) == set().union(*manager.feature_data)
        assert manager.feature_df.loc[0, "line_len_-1"] == -1
        assert manager.feature_df.loc[1, "line_len_-1"] == len("Section 1")
        assert "section" in manager.feature_data[0]

    def test_short_document_builds_one_row_per_line(self, tmp_path, monkeypatch) -> None:
        """This used to raise UnboundLocalError: the window loop never ran, so
        the keyword checks read a loop variable that was never assigned."""
        doc = tmp_path / "tiny.txt"
        doc.write_text("only\nthree\nlines\n", encoding="utf-8")
        monkeypatch.setattr(
            seg_module,
            "ensure_documents_in_folder",
            lambda positions, target_path, mapping: {str(doc): []},
        )
        manager = SectionSegmentizerTrainManager()
        manager.build_features("repo", "target")
        assert len(manager.feature_data) == 3
        assert manager.target_data == [0, 0, 0]


class TestTrainHelpers:
    def test_train_logistic_regression_returns_a_fitted_model(self) -> None:
        """This used to raise: it asked lbfgs for an l1 penalty, which lbfgs
        does not support, so the method could never return a model."""
        manager = SectionSegmentizerTrainManager()
        manager.feature_df = _tiny_frame()
        manager.target_data = [0, 1, 0, 1]

        model = manager.train_logistic_regression()

        assert model.l1_ratio == 1
        assert model.solver == "saga"
        assert list(model.predict(manager.feature_df)) == [0, 1, 0, 1]

    def test_train_extra_trees_classifier(self) -> None:
        manager = SectionSegmentizerTrainManager()
        manager.feature_df = _tiny_frame()
        manager.target_data = [0, 1, 0, 1]
        model = manager.train_extra_trees_classifier()
        assert model.n_estimators == 50
        assert list(model.predict(manager.feature_df)) == [0, 1, 0, 1]

    def test_train_decision_tree(self) -> None:
        manager = SectionSegmentizerTrainManager()
        manager.feature_df = _tiny_frame()
        manager.target_data = [0, 1, 0, 1]
        model = manager.train_decision_tree()
        assert model.max_leaf_nodes == 256
        assert list(model.predict(manager.feature_df)) == [0, 1, 0, 1]


class TestTrainedModelWorksAtRuntime:
    """A model has to survive the whole way: build, train, save, load, predict."""

    TEXT = "\n".join(
        line for i in range(1, 13) for line in (f"SECTION {i}", f"The tenant shall pay amount {i} each month.", "")
    )

    @pytest.fixture
    def manager(self, tmp_path, monkeypatch) -> SectionSegmentizerTrainManager:
        path = tmp_path / "lease.txt"
        path.write_text(self.TEXT, encoding="utf-8")
        monkeypatch.setattr(seg_module, "ensure_documents_in_folder", lambda *_: {str(path): list(range(0, 36, 3))})
        manager = SectionSegmentizerTrainManager()
        manager.build_features("samples", str(tmp_path))
        return manager

    def test_columns_are_in_the_order_the_runtime_sends(self, manager) -> None:
        doc = sections.build_document_line_distribution(self.TEXT)
        names = sections.get_section_feature_names(36, 3, 3, include_doc=doc)
        assert list(manager.feature_df.columns) == sorted(names)

    @pytest.mark.parametrize("train", ["train_decision_tree", "train_extra_trees_classifier"])
    def test_saved_model_is_the_one_the_runtime_loads(self, manager, tmp_path, monkeypatch, capsys, train) -> None:
        monkeypatch.setattr(sections, "MODULE_PATH", str(tmp_path))
        manager.dump_model_on_project_level(getattr(manager, train)())
        assert "section_segmenter.skops is updated" in capsys.readouterr().out

        # The same call as in ``SectionSegmenterModel``: it asks for the .pickle
        # and has to come back with the .skops that was just saved.
        (tmp_path / "section_segmenter.pickle").write_bytes(b"an old model")
        model = load_bundled_model(tmp_path / "section_segmenter.pickle", extra_trusted=PACKAGED_EXTRA_TRUSTED)
        monkeypatch.setattr(sections.SectionSegmenterModel, "SECTION_SEGMENTER_MODEL", model)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            found = list(sections.get_sections(self.TEXT))
        assert [section.splitlines()[0] for section in found] == [f"SECTION {i}" for i in range(1, 13)]


def test_labels_are_line_numbers_of_the_document() -> None:
    """``99118`` was a missing comma between 99 and 118."""
    path = "/samples/agreements/software_license/1100644_2016-11-21_SOFTWARE LICENSE AGREEMENT.txt"
    lines = (Path(lexnlp.__file__).parents[1] / "test_data" / "1100644_2016-11-21").read_text("utf-8").splitlines()
    labels = SECTION_BREAK_POSITIONS[path]
    assert labels == sorted(labels)
    assert labels[-1] < len(lines)
    assert [lines[i].strip() for i in labels if 95 < i < 122] == ["4.2", "4.3"]


@pytest.mark.parametrize("path", SECTION_BREAK_POSITIONS)
def test_labels_are_in_order_without_repeats(path) -> None:
    labels = SECTION_BREAK_POSITIONS[path]
    assert labels == sorted(set(labels))


@pytest.mark.parametrize(
    ("folder", "name", "copy", "pattern"),
    [
        (
            "software_license",
            "1100644_2016-11-21_SOFTWARE LICENSE AGREEMENT.txt",
            "1100644_2016-11-21",
            r"B\.\d |\d+\.(\d+)?(?!\.?\d)|Section \d|Schedule [A-C] ",
        ),
        (
            "software_license",
            "1582586_2015-08-31_SOFTWARE LICENSE AND ROYALTY AGREEMENT.txt",
            "1582586_2015-08-31",
            r"\d+\.(\d+)?(?!\.?\d)|SCHEDULE A|EXHIBIT [AB]",
        ),
        # A letter whose own top-level provisions are (a) to (j).
        ("employment", "1031296_2004-11-04_EX-10.41 EMPLOYMENT AGREEMENT.txt", "1031296_2004-11-04", r"\([a-j]\)"),
    ],
)
def test_labels_point_at_section_starts(folder, name, copy, pattern) -> None:
    lines = (Path(lexnlp.__file__).parents[1] / "test_data" / copy).read_text("utf-8").splitlines()
    for label in SECTION_BREAK_POSITIONS[f"/samples/agreements/{folder}/{name}"]:
        assert re.match(pattern, lines[label].strip()), (label, lines[label])


class TestBuildDocumentDistribution:
    def test_raw_counts_without_norm(self) -> None:
        manager = SectionSegmentizerTrainManager()
        dist = manager._build_document_distribution("ab\na", norm=False)
        assert dist["doc_char_a"] == 2
        assert dist["doc_char_b"] == 1
        assert dist["doc_startchar_a"] == 2
        assert dist["doc_startchar_b"] == 0

    def test_non_printable_start_char_counts_as_other(self) -> None:
        manager = SectionSegmentizerTrainManager()
        dist = manager._build_document_distribution("abc\n\u2603 snowman", norm=False)
        assert dist["doc_startchar_other"] == 1
        assert dist["doc_startchar_a"] == 1

    def test_blank_lines_are_skipped(self) -> None:
        manager = SectionSegmentizerTrainManager()
        dist = manager._build_document_distribution("   \nabc", norm=False)
        assert dist["doc_startchar_a"] == 1
        assert sum(v for k, v in dist.items() if k.startswith("doc_startchar")) == 1

    def test_norm_scales_to_one(self) -> None:
        manager = SectionSegmentizerTrainManager()
        dist = manager._build_document_distribution("ab\na", norm=True)
        char_total = sum(v for k, v in dist.items() if k.startswith("doc_char"))
        start_total = sum(v for k, v in dist.items() if k.startswith("doc_startchar"))
        assert char_total == pytest.approx(1.0)
        assert start_total == pytest.approx(1.0)


class TestBuildSectionBreakFeatures:
    def test_window_defaults_survive_short_windows(self) -> None:
        """The shortened window used to be written back to the manager, so one
        line near a document edge narrowed the window of every later line."""
        manager = SectionSegmentizerTrainManager()
        lines = ["Section 1", "body", "tail", "more", "end"]
        first = manager._build_section_break_features(lines, 0)
        last = manager._build_section_break_features(lines, 4)
        assert (manager.line_window_pre, manager.line_window_post) == (3, 3)
        assert first["line_len_0"] == len("Section 1")
        assert "line_len_-1" not in first
        assert "line_len_-3" in last
        assert "line_len_1" not in last

    @pytest.mark.parametrize("line_count", [1, 2, 3, 4, 5, 6, 7, 12])
    def test_training_features_match_runtime_features(self, line_count) -> None:
        """A model is only usable if it is trained on the features the runtime
        computes, for every line of a document."""
        manager = SectionSegmentizerTrainManager()
        lines = [f"Section {n}. ARTICLE" if n % 3 == 0 else f"plain text {n};" for n in range(line_count)]
        for line_id in range(line_count):
            expected = build_section_break_features(lines, line_id, 3, 3, include_doc={"doc_char_a": 0.5})
            assert manager._build_section_break_features(lines, line_id, include_doc={"doc_char_a": 0.5}) == expected

    def test_keyword_flags_ignore_neighbouring_lines(self) -> None:
        manager = SectionSegmentizerTrainManager()
        features = manager._build_section_break_features(["Section One", "plain text", "Article Ten"], 1)
        flags = ("section", "SECTION", "Section", "article", "ARTICLE", "Article", "sw_section", "sw_article")
        assert [features[flag] for flag in flags] == [0] * len(flags)

    def test_keyword_flags_come_from_the_target_line(self) -> None:
        manager = SectionSegmentizerTrainManager()
        lines = ["x", "section SECTION Section article ARTICLE Article", "y", "z", "w", "v"]
        features = manager._build_section_break_features(lines, 1)
        flags = ("section", "SECTION", "Section", "article", "ARTICLE", "Article", "sw_section")
        assert [features[flag] for flag in flags] == [1] * len(flags)
        assert features["sw_article"] == 0

    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            ("Article 1. terms:", (False, True, False, False)),
            ("1st section 2", (False, False, True, True)),
            ("(a) text", (True, False, False, False)),
            ("", (False, False, False, False)),
        ],
    )
    def test_edge_character_flags(self, line, expected) -> None:
        manager = SectionSegmentizerTrainManager()
        features = manager._build_section_break_features(["x", line, "y", "z", "w", "v"], 1)
        names = ("first_char_punct", "last_char_punct", "first_char_number", "last_char_number")
        assert tuple(features[name] for name in names) == expected

    def test_char_counts_and_doc_distribution(self) -> None:
        manager = SectionSegmentizerTrainManager()
        lines = ["aab", "x", "y", "z", "w"]
        features = manager._build_section_break_features(lines, 0)
        assert features["char_a"] == 2
        assert features["char_b"] == 1
        assert "doc_char_a" not in features
        with_doc = manager._build_section_break_features(lines, 1, include_doc={"doc_char_a": 0.5})
        assert with_doc["doc_char_a"] == 0.5

    def test_line_statistics(self) -> None:
        manager = SectionSegmentizerTrainManager()
        lines = ["  Hello World  ", "x", "y", "z", "w"]
        features = manager._build_section_break_features(lines, 0)
        assert features["line_len_0"] == len("  Hello World  ")
        assert features["line_lenstrip_0"] == len("Hello World")
        assert features["line_title_case_0"] == ("  Hello World  ".title() == "  Hello World  ")
        assert features["line_n_alpha_0"] > 0
        assert features["line_n_whitespace_0"] > 0
