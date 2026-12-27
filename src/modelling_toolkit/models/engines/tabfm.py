"""TabFM, a network trained once on millions of invented tables, from Google.

How it is used is in ``models/pretrained.py``. The weights are about 6.6 GB, and may not be used
commercially, so nothing is downloaded until the user accepts their licence.
"""

from __future__ import annotations

from typing import Any

from modelling_toolkit.core.settings import announce
from modelling_toolkit.models.engines import Fitted, Task, engine, require
from modelling_toolkit.models.pretrained import Pretrained

LICENCE = "https://huggingface.co/google/tabfm-1.0.0-pytorch/blob/main/LICENSE"
TERMS = (
    "TabFM is for research and internal tests only. Its licence does not allow commercial or "
    "production use, or using its results in commercial decisions or work for clients."
)


@engine("tabfm")
class TabFM(Pretrained):
    suits = "Research only: see its licence"
    own = {"accept_license": False}

    def check_params(self, params: dict[str, Any]) -> None:
        if params.get("accept_license") is not True:
            raise ValueError(
                f"{TERMS} Read it at {LICENCE}. If you accept it and your use is allowed, pass "
                'params={"accept_license": True}, or "tabfm.accept_license" in a combination.'
            )

    def fit(self, task: Task) -> Fitted:
        fitted = super().fit(task)
        fitted.notes.append(TERMS)
        return fitted

    def load(self, task: str, params: dict[str, Any], device: str) -> Any:
        self.check_params(params)
        announce(f"{TERMS} Using it now. The first time, it downloads 6.6 GB from Hugging Face.")
        return require("sdm", "neural").models.TabFM(task=task, accept_license=True, device=device)
