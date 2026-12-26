"""The bundled regulation trigger files must yield triggers."""

from __future__ import annotations

import pytest
from pandas import DataFrame

from lexnlp.extract.es import regulations as es_regulations
from lexnlp.extract.pt import regulations as pt_regulations


@pytest.mark.parametrize("module", [es_regulations, pt_regulations], ids=["es", "pt"])
def test_unusable_trigger_file_is_an_error(monkeypatch, module) -> None:
    """Bad CSV rows are skipped, so a damaged file could leave no triggers and
    a parser that silently finds nothing."""
    empty = DataFrame({"trigger": [], "position": []})
    monkeypatch.setattr(module, "read_csv", lambda *args, **kwargs: empty)
    with pytest.raises(ValueError, match=r"No regulation triggers loaded from .*regulations\.csv"):
        module.RegulationsParser()
