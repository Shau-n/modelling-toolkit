"""TabICLv2, a network trained once on millions of invented tables, from Inria.

How it is used is in ``models/pretrained.py``. The weights are about 110 MB.
"""

from __future__ import annotations

from typing import Any

from modelling_toolkit.core.settings import announce
from modelling_toolkit.models.engines import engine, require
from modelling_toolkit.models.pretrained import Pretrained


@engine("tabicl")
class TabICL(Pretrained):
    suits = "A second opinion to kumo"

    def load(self, task: str, params: dict[str, Any], device: str) -> Any:
        announce("Using TabICLv2, downloaded from Hugging Face the first time.")
        return require("sdm", "neural").models.TabICLv2(task=task, device=device)
