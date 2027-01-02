"""Model serialization helpers.

LexNLP historically persisted scikit-learn pipelines via ``pickle`` /
``cloudpickle`` / ``joblib``. Those formats are tightly coupled to the
Python / sklearn versions that produced them (see the tree-pickle ABI
break between sklearn 1.2 and 1.3+) and they execute arbitrary code on
load, making them unsuitable as a persistence target for shipped
artifacts.

This module introduces `skops.io <https://skops.readthedocs.io/>`_ as
the forward-looking successor. ``skops`` serializes sklearn estimators
via a restricted schema that does not execute arbitrary code on load.

``CANONICAL_SUFFIX`` is the extension used for new artifacts written by
``dump_model``. ``load_model`` accepts either ``.skops`` files or any
legacy pickle-based file (``.pickle`` / ``.cloudpickle`` / joblib) so
existing bundled assets continue to work while we migrate.
"""

from __future__ import annotations

import logging
import pickle
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any
from zipfile import ZIP_DEFLATED

import numpy
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.tree import DecisionTreeClassifier, _tree
from skops.io import dump as _skops_dump
from skops.io import get_untrusted_types
from skops.io import load as _skops_load

LOGGER = logging.getLogger(__name__)

CANONICAL_SUFFIX = ".skops"
_LEGACY_SUFFIXES = frozenset({".pickle", ".pkl", ".cloudpickle", ".joblib"})
#: Guards ``_active_tree_shims``; held only to install or remove the shims.
_sklearn_patch_lock = threading.Lock()
#: Number of loads in progress, and sklearn's own functions to put back.
_active_tree_shims: dict[str, Any] = {"loads": 0, "originals": None}

#: Explicit allow-list of custom-type names accepted when loading a skops
#: artifact with ``trusted=True``. Anything outside this set causes a load
#: failure even with ``trusted=True``, which prevents an attacker-controlled
#: artifact from smuggling unknown types past the skops gate. Callers that
#: legitimately need to load a broader set of types can extend it via the
#: ``extra_trusted`` argument on :func:`load_model` / :func:`_load_skops`.
DEFAULT_TRUSTED_ALLOWLIST: frozenset[str] = frozenset(
    {
        # NumPy ------------------------------------------------------------
        "numpy.ndarray",
        "numpy.dtype",
        "numpy.int8",
        "numpy.int16",
        "numpy.int32",
        "numpy.int64",
        "numpy.float32",
        "numpy.float64",
        "numpy.bool_",
        # scikit-learn core ----------------------------------------------
        "sklearn.pipeline.Pipeline",
        "sklearn.pipeline.FeatureUnion",
        "sklearn.compose._column_transformer.ColumnTransformer",
        "sklearn.preprocessing._data.StandardScaler",
        "sklearn.preprocessing._data.MinMaxScaler",
        "sklearn.preprocessing._data.RobustScaler",
        "sklearn.preprocessing._label.LabelEncoder",
        "sklearn.preprocessing._encoders.OneHotEncoder",
        "sklearn.feature_extraction.text.TfidfVectorizer",
        "sklearn.feature_extraction.text.CountVectorizer",
        "sklearn.feature_extraction.text.TfidfTransformer",
        # sklearn estimators LexNLP actually ships ------------------------
        "sklearn.linear_model._logistic.LogisticRegression",
        "sklearn.linear_model._logistic.LogisticRegressionCV",
        "sklearn.ensemble._forest.RandomForestClassifier",
        "sklearn.ensemble._forest.ExtraTreesClassifier",
        "sklearn.ensemble._hist_gradient_boosting.gradient_boosting.HistGradientBoostingClassifier",
        "sklearn.tree._classes.DecisionTreeClassifier",
        "sklearn.svm._classes.LinearSVC",
        "sklearn.feature_selection._univariate_selection.SelectKBest",
        "sklearn.feature_selection._univariate_selection.f_classif",
        "sklearn.feature_selection._univariate_selection.chi2",
        "sklearn.feature_selection._univariate_selection.f_regression",
        # NLTK tokenizer types embedded in bundled segmenter artifacts ----
        "nltk.tokenize.punkt.PunktSentenceTokenizer",
        "nltk.tokenize.punkt.PunktParameters",
        "nltk.tokenize.punkt.PunktLanguageVars",
        "nltk.tokenize.punkt.PunktToken",
        # LexNLP's own token-sequence classifier, embedded in the bundled
        # definition/term detector artifacts. Trusting our own class is safe
        # and keeps the skops gate closed to everything else.
        "lexnlp.extract.ml.classifier.token_sequence_model.TokenSequenceClassifierModel",
    }
)

#: Extra types trusted only for artifacts that ship inside the ``lexnlp``
#: package. skops 0.15 stopped trusting ``Tree`` by default because a crafted
#: tree can make sklearn read out of bounds (GHSA-qjp4-vm3r-x9pp). Our own
#: artifacts are part of the installed package, so they are as trustworthy as
#: the code; a tree from any other path must be allowed explicitly by the
#: caller through ``extra_trusted``.
PACKAGED_EXTRA_TRUSTED: tuple[str, ...] = ("sklearn.tree._tree.Tree",)

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def packaged_extra_trusted(path: str | Path) -> tuple[str, ...]:
    """Return the extra types to trust for ``path``.

    That is :data:`PACKAGED_EXTRA_TRUSTED` when ``path`` resolves to a file
    inside the installed ``lexnlp`` package, and nothing otherwise.
    """

    if Path(path).resolve().is_relative_to(_PACKAGE_ROOT):
        return PACKAGED_EXTRA_TRUSTED
    return ()


def is_skops_path(path: Path) -> bool:
    """Return ``True`` when ``path`` is a skops artifact (by suffix)."""

    return path.suffix.lower() == CANONICAL_SUFFIX


def load_bundled_model(legacy_path: str | Path, *, extra_trusted: tuple[str, ...] = ()) -> Any:
    """Load a bundled artifact, preferring its ``.skops`` sibling.

    LexNLP ships several legacy ``.pickle`` artifacts that have a re-exported
    ``.skops`` sibling. Loaders that want the safer skops path with no risk
    of falling through to the pickle ABI break call this helper, which:

    1. checks for ``Path(legacy_path).with_suffix('.skops')`` and loads that
       (with ``trusted=True`` against :data:`DEFAULT_TRUSTED_ALLOWLIST`, plus
       :data:`PACKAGED_EXTRA_TRUSTED` when the file ships in the package);
    2. otherwise falls back to ``load_model(legacy_path)`` so callers can
       keep the bundled pickle for development setups that did not run
       ``scripts/reexport_bundled_sklearn_models.py``.
    """

    legacy = Path(legacy_path)
    skops_sibling = legacy.with_suffix(CANONICAL_SUFFIX)
    if skops_sibling.exists():
        return load_model(
            skops_sibling,
            trusted=True,
            extra_trusted=packaged_extra_trusted(skops_sibling) + tuple(extra_trusted),
        )
    return load_model(legacy, extra_trusted=extra_trusted)


def dump_model(obj: Any, path: Path) -> Path:
    """Persist ``obj`` at ``path`` using skops.

    ``path`` is normalized to use :data:`CANONICAL_SUFFIX` so callers
    cannot accidentally round-trip a skops artifact through a legacy
    pickle extension.
    """

    path = Path(path)
    if not is_skops_path(path):
        path = path.with_suffix(CANONICAL_SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    _skops_dump(obj, path, compression=ZIP_DEFLATED, compresslevel=9)
    return path


def _load_legacy(path: Path) -> Any:
    """Load a legacy pickle / cloudpickle / joblib artifact.

    Legacy loaders are imported lazily because ``cloudpickle`` and
    ``joblib`` are optional for skops-only consumers.
    """

    suffix = path.suffix.lower()
    if suffix in (".pickle", ".pkl"):
        with path.open("rb") as file:
            # Run the raw-pickle path inside the same sklearn-tree patch as
            # the joblib path so pre-1.3 Tree node dtypes upgrade on load
            # even for uncompressed pickles (e.g. ``addresses_clf.pickle``
            # which starts with the raw protocol-4 framing byte 0x80).
            try:
                with _patched_sklearn_tree_loader():
                    return _patch_legacy_sklearn_estimator(pickle.load(file))
            except (pickle.UnpicklingError, ValueError, EOFError, AttributeError) as exc:
                # Older joblib payloads — including ``compress=0`` ones that do
                # NOT start with the zlib framing byte — can fail the raw
                # ``pickle.load`` path because joblib prepends its own header.
                # Always retry via the joblib loader and only re-raise the
                # original exception if joblib also rejects the file.
                LOGGER.debug("Falling back to joblib-compatible legacy loader: %s", path)
                try:
                    return _load_legacy_joblib(path)
                except Exception:
                    raise exc
    if suffix == ".cloudpickle":
        from cloudpickle import load as cloudpickle_load

        with path.open("rb") as file, _patched_sklearn_tree_loader():
            return _patch_legacy_sklearn_estimator(cloudpickle_load(file))
    if suffix == ".joblib":
        return _load_legacy_joblib(path)
    # Reject unknown suffixes instead of attempting unsafe deserialization
    raise ValueError(
        f"Unsupported file suffix '{suffix}' for legacy model loading. "
        f"Expected one of: {', '.join(sorted(_LEGACY_SUFFIXES))}"
    )


def _load_legacy_joblib(path: Path | IO[bytes]) -> Any:
    """Load a legacy joblib artifact with sklearn tree ABI shims when needed."""

    import joblib

    with _patched_sklearn_tree_loader():
        return _patch_legacy_sklearn_estimator(joblib.load(path))


_CATEGORICAL_TREE_ATTRIBUTES = (
    "categorical_features",
    "is_categorical_",
    "_categorical_encoder",
    "_preprocessor",
    "_categorical_counts",
)

# Values of a tree node's ``split_kind`` (sklearn/tree/_utils.pxd).
_SPLIT_LEAF = -1
_SPLIT_NUMERIC = 0


def _upgrade_tree_nodes(nodes: Any, expected_dtype: Any) -> Any:
    """Return ``nodes`` in the node layout of the installed sklearn.

    Fields added since the model was saved get the value that keeps its
    predictions: missing values never go left (1.3) and every split is numeric
    (1.10). An array that is not an older layout is returned untouched, for
    sklearn's own validation to judge.
    """

    names = getattr(getattr(nodes, "dtype", None), "names", None)
    expected_names = getattr(expected_dtype, "names", None)
    if not names or not expected_names:
        return nodes
    added = set(expected_names) - set(names)
    if (
        not added
        or not set(names) <= set(expected_names)
        or not added <= {"missing_go_to_left", "left_cat_bitset", "split_kind"}
    ):
        return nodes
    upgraded = numpy.zeros(nodes.shape, dtype=expected_dtype)
    for name in names:
        upgraded[name] = nodes[name]
    if "split_kind" in added:
        upgraded["split_kind"] = numpy.where(nodes["left_child"] == -1, _SPLIT_LEAF, _SPLIT_NUMERIC)
    return upgraded


def _leaf_counts_to_fractions(tree: Any) -> None:
    """Rewrite the nodes of a classification tree saved before sklearn 1.3.

    Those trees hold the number of training samples per class. Since 1.3
    sklearn expects the fraction per class and returns the stored values as
    probabilities, so counts gave "probabilities" above 1 and made a forest
    favour its trees with the largest leaves. Trees that already hold fractions
    are not touched.
    """
    totals = tree.value.sum(axis=2, keepdims=True)
    totals[totals == 0.0] = 1.0  # trained with zero sample weights: keep the zeros
    if not numpy.allclose(totals, 1.0):
        tree.value[...] = tree.value / totals


def _patch_legacy_sklearn_estimator(obj: Any, _seen: set[int] | None = None) -> Any:
    """Populate sklearn runtime attrs that older pickles did not persist.

    Walks containers (dict/list/tuple/set), sklearn pipelines (``steps``),
    ensembles (``estimators_``) and finally any arbitrary ``__dict__`` so
    classifiers nested inside non-sklearn wrapper classes (e.g.
    :class:`BaseTokenSequenceClassifierModel`) also receive the shims.
    ``_seen`` breaks cycles by object id.
    """

    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return obj
    _seen.add(oid)

    if isinstance(obj, dict):
        for value in obj.values():
            _patch_legacy_sklearn_estimator(value, _seen)
        return obj
    # Gradient boosting keeps its trees in an array of objects.
    if isinstance(obj, numpy.ndarray):
        for value in obj.ravel().tolist() if obj.dtype == object else ():
            _patch_legacy_sklearn_estimator(value, _seen)
        return obj
    if isinstance(obj, (list, tuple, set)):
        for value in obj:
            _patch_legacy_sklearn_estimator(value, _seen)
        return obj

    if hasattr(obj, "steps"):
        for _, step in obj.steps:
            _patch_legacy_sklearn_estimator(step, _seen)

    # sklearn 1.10 reads ``LogisticRegressionCV.l1_ratios`` while predicting.
    # Models fitted before it existed as a tuple have ``None`` or nothing there;
    # ``(0.0,)`` is the pure-L2 default. It only affects fitting and tags, never
    # the fitted coefficients.
    if isinstance(obj, LogisticRegressionCV) and getattr(obj, "l1_ratios", None) is None:
        obj.l1_ratios = (0.0,)
    # The bundled section model is saved without its loss, a compiled object that is
    # named differently in each sklearn version. Prediction needs it back.
    if isinstance(obj, GradientBoostingClassifier) and getattr(obj, "_loss", ...) is None:
        obj._loss = obj._get_loss(sample_weight=None)
    if hasattr(obj, "base_estimator") and not hasattr(obj, "estimator"):
        obj.estimator = obj.base_estimator
    # sklearn 1.10 added categorical features to trees and forests and reads
    # these while predicting; ``None`` means every feature is numeric.
    if hasattr(obj, "tree_") or hasattr(obj, "estimators_"):
        for name in _CATEGORICAL_TREE_ATTRIBUTES:
            if not hasattr(obj, name):
                setattr(obj, name, None)
    if isinstance(obj, DecisionTreeClassifier) and hasattr(obj, "tree_"):
        _leaf_counts_to_fractions(obj.tree_)
    if hasattr(obj, "tree_") and not hasattr(obj, "monotonic_cst"):
        obj.monotonic_cst = None
    if hasattr(obj, "estimators_") and not hasattr(obj, "monotonic_cst"):
        obj.monotonic_cst = None
        for estimator in obj.estimators_:
            _patch_legacy_sklearn_estimator(estimator, _seen)
        if hasattr(obj, "estimator"):
            _patch_legacy_sklearn_estimator(obj.estimator, _seen)

    # Recurse into plain Python wrapper objects (e.g. a
    # ``BaseTokenSequenceClassifierModel`` that stores a real sklearn
    # ``Pipeline`` on ``.model``) so their nested estimators also pick up
    # the shims. Guard with ``__dict__`` so we skip Cython / built-in
    # types whose attribute storage is opaque.
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        try:
            attrs = vars(obj).values()
        except TypeError:  # pragma: no cover — __dict__ proxy objects
            attrs = ()
        for value in attrs:
            # Skip primitives to avoid pointless recursion.
            if isinstance(value, (str, bytes, int, float, bool, type(None))):
                continue
            _patch_legacy_sklearn_estimator(value, _seen)

    return obj


@contextmanager
def _patched_sklearn_tree_loader():
    """Let sklearn load trees saved by an older sklearn.

    Two things changed: the layout of the node array (1.3 and 1.10, see
    :func:`_upgrade_tree_nodes`), and the ``Tree`` constructor, which since 1.10
    also takes the number of categories of each feature (-1 when numeric).

    The shims are installed by the first load and removed by the last. No lock
    is held while loading: unpickling a model can import a module that loads
    another one, in this thread or in one that is waiting for the same import.
    Trees in the current format pass through the shims unchanged.
    """

    with _sklearn_patch_lock:
        if _active_tree_shims["loads"] == 0:
            _active_tree_shims["originals"] = _install_tree_shims()
        _active_tree_shims["loads"] += 1
    try:
        yield
    finally:
        with _sklearn_patch_lock:
            _active_tree_shims["loads"] -= 1
            if _active_tree_shims["loads"] == 0:
                _tree._check_node_ndarray, _tree.Tree = _active_tree_shims["originals"]
                _active_tree_shims["originals"] = None


def _install_tree_shims() -> tuple[Any, Any]:
    """Replace sklearn's node check and ``Tree``; return the originals."""
    original_check, original_tree = _tree._check_node_ndarray, _tree.Tree

    def compat(node_ndarray, expected_dtype):
        return original_check(_upgrade_tree_nodes(node_ndarray, expected_dtype), expected_dtype)

    def compat_tree(n_features, n_classes, n_outputs, *n_categories):
        if not n_categories and "split_kind" in _tree.NODE_DTYPE.names:
            n_categories = (numpy.full(n_features, -1, dtype=numpy.intp),)
        return original_tree(n_features, n_classes, n_outputs, *n_categories)

    _tree._check_node_ndarray = compat
    _tree.Tree = compat_tree
    return original_check, original_tree


def load_model(
    path: Path,
    *,
    trusted: bool = False,
    extra_trusted: tuple[str, ...] = (),
) -> Any:
    """Load a model written by :func:`dump_model` or by a legacy dumper.

    ``trusted=True`` intersects the artifact's declared custom types with
    :data:`DEFAULT_TRUSTED_ALLOWLIST` (plus ``extra_trusted`` if
    supplied) before handing them to :func:`skops.io.load`. Anything
    outside the allow-list triggers a load failure, so an
    attacker-controlled artifact cannot smuggle unknown types past the
    skops gate even with ``trusted=True``. The default (``trusted=False``)
    keeps the original fail-closed path.
    """

    path = Path(path)
    if is_skops_path(path):
        return _load_skops(path, trusted=trusted, extra_trusted=extra_trusted)

    if path.suffix.lower() in _LEGACY_SUFFIXES:
        LOGGER.debug("Loading legacy model via pickle-family loader: %s", path)
        return _load_legacy(path)

    # Unknown suffixes must not silently fall back to pickle-family loaders
    # because that broadens the unsafe deserialization surface. Try skops
    # (some skops artifacts may not use the canonical suffix); otherwise
    # surface a ValueError listing the supported suffixes.
    try:
        return _load_skops(path, trusted=trusted, extra_trusted=extra_trusted)
    except Exception as exc:
        raise ValueError(
            f"Unsupported model suffix '{path.suffix}'. Use '{CANONICAL_SUFFIX}' or one of {sorted(_LEGACY_SUFFIXES)}."
        ) from exc


def _load_skops(
    path: Path,
    *,
    trusted: bool,
    extra_trusted: tuple[str, ...] = (),
) -> Any:
    """Invoke :func:`skops.io.load` with a ``trusted`` argument that
    matches the current skops API (list of allowed custom type names).

    When ``trusted=True`` we intersect the artifact's declared custom
    types with :data:`DEFAULT_TRUSTED_ALLOWLIST` (plus ``extra_trusted``)
    so an attacker-controlled artifact cannot smuggle unknown types
    past the skops gate even with ``trusted=True``.
    """

    if not trusted:
        # Fail-closed path: hand an empty list so skops enforces its own
        # default trusted set and raises UntrustedTypesFoundException.
        # Avoid scanning the artifact's declared types on this common path.
        return _skops_load(path, trusted=[])

    declared = list(get_untrusted_types(file=path) or [])
    allowed = DEFAULT_TRUSTED_ALLOWLIST | frozenset(extra_trusted)
    rejected = [name for name in declared if name not in allowed]
    if rejected:
        raise ValueError(
            f"Refusing to load skops artifact {path}: contains types outside "
            f"the trusted allow-list: {sorted(rejected)}. Extend the "
            "allow-list via the ``extra_trusted`` argument if these are "
            "known-safe for your deployment."
        )
    with _patched_sklearn_tree_loader():
        return _patch_legacy_sklearn_estimator(_skops_load(path, trusted=declared))
