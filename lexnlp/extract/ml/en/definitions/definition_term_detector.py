__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import numpy
import pandas
from sklearn.ensemble import RandomForestClassifier

from lexnlp.extract.ml.detector.artifact_detector import ArtifactDetector
from lexnlp.extract.ml.detector.detecting_settings import DetectingSettings
from lexnlp.extract.ml.detector.sample_processor import get_target_start_end_from_corgetes, process_sample


class DefinitionTermDetector(ArtifactDetector):
    def predict_classes(self, feature_data: numpy.ndarray) -> numpy.ndarray:
        """
        Let each tree of a forest vote with the training weight of the leaf it reaches.

        Equal votes, sklearn's default and what LexNLP 2.3.0 did, miss most terms in
        contracts the model was not trained on: F1 0.46 (recall 0.36) against 0.68
        (recall 0.77) here. ``test_definition_quality.py`` holds the labelled sentences.
        """
        forest = self.model.model
        if not isinstance(forest, RandomForestClassifier):
            return super().predict_classes(feature_data)
        rows = numpy.asarray(feature_data, dtype=numpy.float32)
        votes = numpy.zeros((rows.shape[0], len(forest.classes_)))
        for estimator in forest.estimators_:
            tree = estimator.tree_
            leaves = tree.apply(rows)
            votes += tree.value[leaves, 0, :] * tree.weighted_n_node_samples[leaves, None]
        return forest.classes_.take(votes.argmax(axis=1))

    def process_sample(
        self, sample_df: pandas.DataFrame, build_target_data: bool = False
    ) -> numpy.ndarray | tuple[numpy.ndarray, numpy.ndarray]:
        return process_sample(
            sample_df,
            self.model,
            get_target_start_end=get_target_start_end_from_corgetes,
            column_name_formatted="labels",
        )

    def train_and_save(
        self,
        settings: DetectingSettings,
        train_file: str,
        train_size: int = -1,
        save_path: str = "",
        compress: bool = False,
    ) -> None:
        # load sample
        train_sample_df = self.read_sample_df(train_file, train_size)

        self.train_and_save_on_dataframe(settings, train_sample_df, save_path, compress)

    def train_and_save_on_dataframe(
        self,
        settings: DetectingSettings,
        train_sample_df: pandas.DataFrame,
        save_path: str = "",
        compress: bool = False,
    ) -> None:
        # setup token match strings in locale
        def_tokens = [
            "shall",
            "includes",
            "including",
            "mean",
            "meaning",
            "referred",
            "known",
            "refers",
            "used",
            "hereby",
            "interpreted",
            "defined",
            "interpreted",
            "collectively",
            "include",
            "individually",
            "together",
            "being",
            "foregoing",
            "purpose",
            "purposed",
        ]

        # create model class
        self.train_and_save_on_tokens(
            def_tokens, save_path, settings, train_sample_df, punc_set=':"()', compress=compress
        )
