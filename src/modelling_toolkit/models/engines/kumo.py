"""NVIDIA Kumo Tabular, a network trained once on millions of invented tables.

How it is used is in ``models/pretrained.py``. The small one has weights of about 110 MB.
"""

from __future__ import annotations

from typing import Any

from modelling_toolkit.core.settings import announce
from modelling_toolkit.models.engines import engine, require
from modelling_toolkit.models.pretrained import Pretrained


@engine("kumo")
class Kumo(Pretrained):
    suits = "Accuracy without fitting"
    own = {"size": "small"}

    def load(self, task: str, params: dict[str, Any], device: str) -> Any:
        size = params["size"]
        announce(f"Using Kumo Tabular ({size}), downloaded from Hugging Face the first time.")
        return require("sdm", "neural").models.KumoTabular(task=task, size=size, device=device)
