"""Loading a model may import a module that loads another model.

Unpickling the contract pipeline does exactly that: it imports the sentence
segmenter, which loads its own bundled model. The loader used to hold a lock
for the whole load, so the inner load waited for the outer one forever.
"""

from __future__ import annotations

import subprocess
import sys
import threading

import pytest
from sklearn.tree import _tree

from lexnlp.ml.model_io import _patched_sklearn_tree_loader

# Runs in a new interpreter, since the modules must not be imported yet.
NESTED_LOAD = """
import sys
from pathlib import Path
from lexnlp.ml.model_io import load_model

path = Path(sys.argv[1])
# A pickle that only names a function: loading it imports the module.
path.write_bytes(b"clexnlp.nlp.en.segments.sentences\\nget_sentence_list\\n.")
assert "lexnlp.nlp.en.segments.sentences" not in sys.modules
assert load_model(path).__name__ == "get_sentence_list"
"""


def test_model_that_imports_another_model_loads(tmp_path) -> None:
    command = [sys.executable, "-W", "ignore", "-c", NESTED_LOAD, str(tmp_path / "model.joblib")]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr


def test_shims_stay_until_the_last_load_ends() -> None:
    """Another thread can load a model while a load is running, and the first
    one to finish must not take the shims away from the other."""
    original = (_tree.Tree, _tree._check_node_ndarray)
    inside, finish = threading.Event(), threading.Event()

    def other_load() -> None:
        with _patched_sklearn_tree_loader():
            inside.set()
            finish.wait(timeout=10)

    thread = threading.Thread(target=other_load, daemon=True)
    with _patched_sklearn_tree_loader():
        thread.start()
        entered = inside.wait(timeout=5)
        shims = (_tree.Tree, _tree._check_node_ndarray)
    after_first = (_tree.Tree, _tree._check_node_ndarray)
    finish.set()
    thread.join(timeout=10)

    assert entered, "the second load waited for the first"
    assert shims != original
    assert after_first == shims
    assert (_tree.Tree, _tree._check_node_ndarray) == original


def test_shims_are_removed_when_a_load_fails() -> None:
    original = (_tree.Tree, _tree._check_node_ndarray)
    with pytest.raises(RuntimeError, match="broken"), _patched_sklearn_tree_loader():
        raise RuntimeError("broken")
    assert (_tree.Tree, _tree._check_node_ndarray) == original
