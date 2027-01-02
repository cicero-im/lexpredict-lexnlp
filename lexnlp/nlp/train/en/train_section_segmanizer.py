__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import codecs
import string
from collections import OrderedDict
from pathlib import Path

import numpy
import pandas
import sklearn
import sklearn.ensemble
import sklearn.linear_model
import sklearn.metrics
import sklearn.tree

from lexnlp.ml.model_io import dump_model
from lexnlp.nlp.train.train_data_manager import ensure_documents_in_folder

# The lines where a section starts, counted from 0 as ``splitlines()`` gives them.
# Marked: the first line of each Article, Section or other top-level provision, each decimal
# subsection (1.1), and each attached Exhibit, Schedule or Annex. A document without numbering
# has its standalone main headings marked.
# Not marked: lettered, roman or three-level (1.1.1) clauses inside a section, tables of contents,
# cross-references, page headers, titles, recitals, signatures, and replacement text that an
# amendment quotes.
SECTION_BREAK_POSITIONS = {
    "/samples/agreements/construction/1002047_1999-08-31_CONSTRUCTION MANAGEMENT AGREEMENT.txt": [
        202,
        219,
        443,
        792,
        829,
        884,
        1164,
        1307,
        1326,
        1592,
        1840,
        1902,
        2007,
        2062,
        2120,
    ],
    "/samples/agreements/construction/1011109_2000-08-14_CONSTRUCTION AGREEMENT (ADDISON).txt": [
        75,
        79,
        97,
        101,
        113,
        117,
        127,
        140,
        144,
        157,
        178,
        182,
        231,
        235,
        269,
        273,
        282,
        286,
        290,
        298,
        302,
        309,
        315,
        319,
        334,
        338,
        419,
    ],  # the last section is 'Exhibit...'
    "/samples/agreements/construction/1011109_2000-08-14_CONSTRUCTION AGREEMENT (BALLANTYNE).txt": [
        78,
        82,
        100,
        104,
        116,
        120,
        130,
        142,
        146,
        159,
        180,
        184,
        232,
        236,
        271,
        275,
        284,
        288,
        292,
        300,
        304,
        311,
        317,
        321,
        335,
        339,
        426,
    ],  # the last section is also 'Exhibit...'
    "/samples/agreements/employment/1046578_2006-08-08_EX-10.32(A) AMENDMENT TO EMPLOYMENT AGREEMENT.txt": [
        58,
        77,
        187,
    ],
    "/samples/agreements/employment/1025953_2005-02-11_EMPLOYMENT AGREEMENT BETWEEN NOVASTAR FINANCIAL, INC. AND GREGORY S. METZ.txt": [
        18,
        49,
        96,
        104,
        170,
        204,
        219,
        247,
        262,
        300,
        343,
        368,
        376,
        435,
        440,
        446,
        451,
        456,
        493,
        499,
        516,
    ],
    "/samples/agreements/employment/1001250_2013-02-27_AMENDMENT TO EMPLOYMENT AGREEMENT-CEDRIC PROUVE.txt": [
        77,
        100,
        118,
        294,
    ],
    "/samples/agreements/employment/1016439_1998-05-15_STEPHEN A. CARNS EMPLOYMENT AGREEMENT.txt": [
        113,
        115,
        121,
        141,
        152,
        162,
        174,
        192,
        197,
        207,
        314,
        316,
        333,
        337,
        342,
        354,
        363,
        370,
        375,
        384,
        388,
        398,
        429,
        433,
        435,
        439,
        450,
        469,
        472,
        486,
        494,
        498,
        507,
        520,
        530,
        540,
        542,
        565,
        589,
        592,
        596,
        606,
        626,
        651,
    ],
    "/samples/agreements/employment/102379_2000-09-12_EMPLOYMENT AGREEMENT.txt": [
        15,
        24,
        81,
        114,
        130,
        174,
        197,
    ],
    "/samples/agreements/employment/18396_2005-09-12_EVP CFO EMPLOYMENT AGREEMENT.txt": [
        228,
    ],
    "/samples/agreements/employment/17843_2007-07-11_EXHIBIT 99.2 EMPLOYMENT AGREEMENT.txt": [
        43,
        48,
        53,
        101,
        108,
        113,
        118,
        165,
        170,
        179,
        184,
    ],
    "/samples/agreements/employment/1001916_2007-12-06_EMPLOYMENT AGREEMENT.txt": [
        18,
        21,
        36,
        39,
        50,
        52,
        56,
        59,
        91,
    ],
    "/samples/agreements/employment/1013761_2000-08-04_EMPLOYMENT AGREEMENT.txt": [
        24,
        28,
        30,
        37,
        44,
        88,
        93,
        98,
        105,
        109,
        114,
        119,
        170,
        199,
    ],
    "/samples/agreements/employment/1013796_2007-10-01_AMENDMENT TO A. SHUCKHART EMPLOYMENT AGREEMENT.txt": [
        65,
        113,
        186,
    ],
    "/samples/agreements/employment/1014507_2012-10-05_LETTER AMENDMENT TO AMENDED AND RESTATED EMPLOYMENT AGREEMENT.txt": [
        54,
        59,
        64,
    ],
    "/samples/agreements/employment/1017829_1999-11-15_EMPLOYMENT AGREEMENT - KELLEY WOOD.txt": [],
    "/samples/agreements/employment/1031296_2004-11-04_EX-10.41 EMPLOYMENT AGREEMENT.txt": [
        58,
        65,
        83,
        143,
        152,
        198,
        222,
        250,
        256,
        259,
    ],
    "/samples/agreements/employment/1036044_2011-05-05_EXECUTIVE EMPLOYMENT AGREEMENT.txt": [
        21,
        35,
        57,
        70,
        113,
        135,
        144,
        155,
        164,
        181,
        190,
        197,
    ],
    "/samples/agreements/employment/1037114_1997-08-25_EMPLOYMENT AGREEMENT BETWEEN D. CRANTS, III.txt": [
        31,
        41,
        95,
        147,
        151,
        175,
        180,
        193,
        200,
        205,
        209,
    ],
    "/samples/agreements/employment/1043186_2013-01-23_EMPLOYMENT AGREEMENT WITH ANDREW L. PUHALA.txt": [
        28,
        33,
        38,
        43,
        47,
        54,
        107,
        112,
        117,
        123,
    ],
    "/samples/agreements/employment/1060846_2002-08-14_EMPLOYMENT AGREEMENT - HARPER.txt": [
        36,
        54,
        63,
        87,
        95,
        105,
        116,
        152,
        193,
        237,
        244,
        251,
        255,
        261,
        269,
        273,
        276,
        283,
    ],
    "/samples/agreements/employment/1081290_2003-08-14_EMPLOYMENT AGREEMENT BY AND BETWEEN REDBACK NETWORKS, INC..txt": [
        25,
        30,
        37,
        43,
    ],
    "/samples/agreements/software_license/1100644_2016-11-21_SOFTWARE LICENSE AGREEMENT.txt": [
        21,
        25,
        29,
        33,
        37,
        41,
        45,
        49,
        67,
        71,
        75,
        79,
        83,
        87,
        91,
        95,
        99,
        118,
        122,
        126,
        130,
        134,
        138,
        142,
        167,
        171,
        175,
        179,
        185,
        207,
        211,
        215,
        219,
        228,
        235,
        266,
        270,
        274,
        278,
        282,
        304,
        308,
        312,
        316,
        355,
        359,
        369,
        387,
        389,
        486,
        502,
        512,
        514,
        518,
        522,
        526,
        528,
        532,
        550,
        552,
        556,
        558,
        562,
        564,
        568,
        570,
        574,
        576,
        580,
        611,
        615,
        617,
        621,
        625,
        629,
    ],
    "/samples/agreements/software_license/1000297_1999-03-16_SOFTWARE LICENSE AGREEMENT.txt": [
        49,
        67,
        78,
        103,
        143,
        155,
        228,
        283,
        327,
        415,
        458,
        470,
        558,
        646,
    ],
    "/samples/agreements/software_license/1004232_1997-08-14_SOFTWARE LICENSE AGREEMENT DATED AS OF 5 13 97.txt": [
        25,
        57,
        68,
        102,
        129,
        149,
        179,
        202,
        226,
        237,
        292,
        332,
        345,
        387,
        396,
        405,
    ],
    "/samples/agreements/software_license/1000495_2003-03-26_AMENDMENT TO OEM-IN SOFTWARE LICENSE AGREEMENT.txt": [
        30,
        59,
        63,
        80,
        128,
        145,
        147,
        265,
        336,
        338,
        343,
        349,
        357,
        372,
        376,
        383,
        390,
        393,
        396,
        399,
        401,
        413,
        488,
        490,
        506,
        521,
        574,
        607,
        623,
        625,
        639,
        660,
        677,
        679,
        749,
        751,
        769,
        780,
        788,
        806,
        824,
        907,
        911,
        913,
        926,
        931,
        944,
        949,
    ],
    "/samples/agreements/software_license/1010026_1997-08-13_SOFTWARE LICENSE AND CO-MARKETING AGREEMENT.txt": [
        48,
        50,
        56,
        62,
        79,
        82,
        85,
        87,
        97,
        110,
        131,
        141,
        160,
        164,
        197,
        211,
        215,
        234,
        251,
        255,
        259,
        264,
        301,
        303,
        346,
        361,
        368,
        370,
        409,
        413,
        434,
        436,
        446,
        455,
        457,
        461,
        476,
        484,
        499,
        507,
        512,
        522,
        545,
        593,
    ],
    "/samples/agreements/software_license/906595_1998-08-19_SOFTWARE LICENSE AGREEMENT.txt": [
        58,
        85,
        100,
        132,
        148,
        160,
        280,
        300,
        330,
        462,
        512,
        530,
        540,
        555,
        560,
        566,
        612,
        618,
        627,
        633,
        696,
        719,
        738,
        753,
        795,
        808,
        844,
    ],
    "/samples/agreements/software_license/1582586_2015-08-31_SOFTWARE LICENSE AND ROYALTY AGREEMENT.txt": [
        73,
        125,
        132,
        139,
        152,
        159,
        167,
        177,
        198,
        205,
        212,
        219,
        226,
        233,
        263,
        269,
        276,
        286,
        357,
        363,
        378,
        387,
        395,
        403,
        412,
        422,
        430,
        438,
        446,
        453,
        517,
        597,
        637,
    ],
}


class SectionSegmentizerTrainManager:
    def __init__(self):
        # Model parameters
        self.line_window_pre = 3
        self.line_window_post = 3

        # Setup feature and target data
        self.feature_data = []
        self.target_data = []
        self.feature_df = None

    def build_features(self, samples_repository_path: str, target_path: str):
        section_break_positions = ensure_documents_in_folder(
            SECTION_BREAK_POSITIONS, target_path, OrderedDict({"/samples/": samples_repository_path})
        )

        # Iterate through files and test
        for file_name in sorted(section_break_positions):
            # Read and get doc distribution
            with codecs.open(file_name, "r", encoding="utf-8") as file_buffer:
                file_text = file_buffer.read()
                doc_distribution = self._build_document_distribution(file_text)

            # Split to lines and iterate
            file_lines = file_text.splitlines()
            for line_id in range(len(file_lines)):
                self.feature_data.append(
                    self._build_section_break_features(file_lines, line_id, include_doc=doc_distribution)
                )
                self.target_data.append(1 if line_id in section_break_positions[file_name] else 0)
                if self.target_data[-1] == 1:
                    # print((file_name, line_id, target_data[-1]))
                    # print(file_lines[line_id])
                    pass
                # Convert to DF
        # Sorted, because ``get_sections`` sends its columns sorted by name and
        # without the names: a model trained on another order reads the wrong ones.
        self.feature_df = pandas.DataFrame(self.feature_data).fillna(-1).sort_index(axis="columns")
        print(f"Feature df dimensions: {self.feature_df.shape}")

    def _feature_matrix(self) -> numpy.ndarray:
        """The features as the plain array that the runtime also passes."""
        return self.feature_df.to_numpy(dtype=float)

    def train_logistic_regression(self):
        # Build model
        # lbfgs supports only the l2 penalty, so asking it for l1 raised
        # ValueError on every call and this method could never return a model.
        # saga is the solver that supports l1. ``l1_ratio=1`` is the pure l1
        # penalty; sklearn 1.10 removed the ``penalty`` argument.
        model_log = sklearn.linear_model.LogisticRegression(l1_ratio=1, C=10.0, solver="saga")
        model_log.fit(self._feature_matrix(), self.target_data)

        # Assess model
        predicted_log = model_log.predict(self._feature_matrix())
        print(sklearn.metrics.classification_report(self.target_data, predicted_log))
        print(sklearn.metrics.f1_score(self.target_data, predicted_log))
        return model_log

    def train_extra_trees_classifier(self):
        # Build model
        model_et = sklearn.ensemble.ExtraTreesClassifier(n_estimators=50)
        model_et.fit(self._feature_matrix(), self.target_data)

        # Assess model
        predicted_et = model_et.predict(self._feature_matrix())
        print(sklearn.metrics.classification_report(self.target_data, predicted_et))
        print(sklearn.metrics.f1_score(self.target_data, predicted_et))
        return model_et

    def train_decision_tree(self):
        # Build model
        model_dt = sklearn.tree.DecisionTreeClassifier(max_leaf_nodes=256, max_features=256)
        model_dt.fit(self._feature_matrix(), self.target_data)

        # Assess model
        predicted_dt = model_dt.predict(self._feature_matrix())
        print(sklearn.metrics.classification_report(self.target_data, predicted_dt))
        print(sklearn.metrics.f1_score(self.target_data, predicted_dt))
        return model_dt

    @classmethod
    def dump_model_on_project_level(cls, model) -> None:
        """
        Save the model as the one ``get_sections`` loads.

        That is the ``.skops`` file. A ``.pickle`` next to it is ignored.
        """
        from lexnlp.nlp.en.segments.sections import MODULE_PATH as SECTIONS_MODULE_PATH

        target_path = dump_model(model, Path(SECTIONS_MODULE_PATH) / "section_segmenter.skops")
        print(f"File {target_path} is updated, size is {target_path.stat().st_size / 1024 / 1024} MB")

    @classmethod
    def _build_document_distribution(cls, text: str, characters=string.printable, norm=True):
        """
        Compute per-character and line-start character distributions for the given document.

        Parameters:
            text (str): Document text to analyze.
            characters (str): Sequence of characters to track; used to form keys `doc_char_{c}` and `doc_startchar_{c}`. Defaults to `string.printable`.
            norm (bool): If True, normalize counts so that all `doc_char_*` values sum to 1 and all `doc_startchar_*` values sum to 1. If False, values are raw counts.

        Returns:
            dict: Mapping of feature names to counts or normalized frequencies. Feature keys include:
                - `doc_char_{c}`: count or normalized frequency of character `c` in the entire text.
                - `doc_startchar_{c}`: count or normalized frequency of lines that start with character `c`.
                - `doc_startchar_other`: count or normalized frequency of lines that start with a character not in `characters`.
        """
        # Build character vector
        v = {}
        for c in characters:
            v[f"doc_char_{c}"] = text.count(c)
            v[f"doc_startchar_{c}"] = 0
        v["doc_startchar_other"] = 0

        # Build line start vector
        for line in text.splitlines():
            if len(line.strip()) > 0:
                c = line.strip()[0]

                if c in characters:
                    v[f"doc_startchar_{c}"] += 1
                else:
                    v["doc_startchar_other"] += 1
            else:
                continue

        # Norm if requested
        if norm:
            total_char = float(sum([b for a, b in v.items() if a.startswith("doc_char")]))
            total_startchar = float(sum([b for a, b in v.items() if a.startswith("doc_startchar")]))

            for k in v:
                if k.startswith("doc_char"):
                    v[k] = v[k] / total_char if total_char else 0.0
                elif k.startswith("doc_startchar"):
                    v[k] = v[k] / total_startchar if total_startchar else 0.0

        return v

    def _build_section_break_features(self, lines, line_id, characters=string.printable, include_doc=None):
        """
        Build the feature vector for one line, using the manager's window sizes.

        This calls the function the runtime segmenter uses, because a model has
        to be trained on the same features it is later given. The separate copy
        that used to live here had drifted: it wrote the shortened window back
        to the manager, so every line after the first saw a narrower context,
        and it read the keyword checks from the last line of the window instead
        of from ``lines[line_id]``.
        """
        # Imported here because the module loads the bundled model on import.
        from lexnlp.nlp.en.segments.sections import build_section_break_features

        return build_section_break_features(
            lines,
            line_id,
            self.line_window_pre,
            self.line_window_post,
            characters=characters,
            include_doc=include_doc,
        )
