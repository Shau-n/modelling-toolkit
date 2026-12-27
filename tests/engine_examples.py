"""What the tests need to know about each engine. A new engine needs one entry here."""

from dataclasses import dataclass, field, replace
from typing import Any


@dataclass(frozen=True)
class Example:
    # Settings that learn a few thousand rows in a second or so
    quick: dict[str, Any] = field(default_factory=dict)
    # The smallest useful model, for measuring the toolkit's own time and for saved_models/
    tiny: dict[str, Any] = field(default_factory=dict)
    # The least correlation with the true mean that ``quick`` must reach on simulated data
    accuracy: float = 0.9
    # Where the engine hands over to its library, whose time is not the toolkit's. None if nearly
    # all of a fit is in the library, which is then too slow to repeat for timing.
    library_calls: tuple[str, ...] | None = ()
    # False if rounding differs between processors, so results cannot be compared with approved ones
    repeatable: bool = True
    # Whether saved_models/ has one, to check on Windows and after every upgrade
    saved: bool = True


TREES = {"n_estimators": 60, "learning_rate": 0.1}
FEW_TREES = {"n_estimators": 20}
LICENCE = {"accept_license": True}  # only the stand-in is used
PRETRAINED = Example(
    {"rows": 4000}, accuracy=0.8, library_calls=None, repeatable=False, saved=False
)

EXAMPLES = {
    "mean": Example(accuracy=0, repeatable=False, saved=False),
    "glm": Example(accuracy=0.98, library_calls=("glum.GeneralizedLinearRegressor.fit",)),
    "gam": Example(accuracy=0.98, library_calls=("glum.GeneralizedLinearRegressor.fit",)),
    "xgboost": Example(
        TREES, FEW_TREES, library_calls=("xgboost.train", "xgboost.QuantileDMatrix.__init__")
    ),
    "iblm": Example(
        FEW_TREES,  # more would overfit, because the GLM has done most of the work
        FEW_TREES,
        library_calls=(
            "glum.GeneralizedLinearRegressor.fit",
            "xgboost.train",
            "xgboost.QuantileDMatrix.__init__",
            "xgboost.Booster.predict",
        ),
    ),
    # Its default of 31 leaves overfits samples this small when the number of trees is fixed.
    "lightgbm": Example({**TREES, "num_leaves": 10}, FEW_TREES, library_calls=("lightgbm.train",)),
    "catboost": Example(
        TREES, FEW_TREES, library_calls=("catboost.CatBoost.fit", "catboost.Pool.__init__")
    ),
    "ebm": Example(
        {"fits": 1},
        {"fits": 1, "interactions": 1, "max_bins": 32, "max_rounds": 10},
        library_calls=("interpret.glassbox.ExplainableBoostingRegressor.fit",),
    ),
    "bayesian_network": Example(),
    "neural_network": Example(
        {"epochs": 12},
        {"epochs": 3, "d_block": 16, "d_embedding": 4},
        library_calls=None,
        repeatable=False,
    ),
    # Saved in the same format as neural_network
    "tabm": Example(
        {"epochs": 12, "k": 4, "d_block": 64},
        {"epochs": 2, "k": 2},
        library_calls=None,
        repeatable=False,
        saved=False,
    ),
    # Their stand-in is rough, and sees a sample. See no_downloads in conftest.py.
    "kumo": PRETRAINED,
    "tabicl": PRETRAINED,
    "tabfm": replace(PRETRAINED, quick={"rows": 4000, **LICENCE}, tiny=LICENCE),
}
