# Your own engines

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

Put a file in a folder outside the toolkit, and its engine works everywhere a built-in one does. The
file stays private to you, and updating the toolkit does not touch it.

```mermaid
flowchart LR
    B["Built-in engines<br>models/engines/"] --> R["Engine names"]
    P["Your folder<br>settings.engines_dir"] --> R
    N["A notebook cell"] --> R
    R --> U["FitModel, CompareModels, BuildModel<br>and everything added with +"]
    U --> C["Cached results"]
    P -. "an edited file means a refit" .-> C
    N -. "so does an edited cell" .-> C
```

## An example

Save this as `my_engines/one_way.py`. It rates on one column, with credibility:

```python
import json

import numpy as np
import polars as pl

from modelling_toolkit.models.engines import Engine, Fitted, engine


@engine("one_way")
class OneWay(Engine):
    def fit(self, task):
        column = task.params["column"]
        level = task.inputs.codes[column] + 1  # 0 is a gap or an unknown level
        size = len(task.encoding.categorical[column]["levels"]) + 1
        weight = np.bincount(level, task.weight, size)
        total = np.bincount(level, task.weight * task.target, size)
        mean = total.sum() / weight.sum()
        prior = task.params.get("prior", 100)
        rates = (total + prior * mean) / (weight + prior)
        names = ["(unknown)", *task.encoding.categorical[column]["levels"]]
        terms = pl.DataFrame({"feature": column, "level": names, "relativity": rates / mean})
        state = {"column": column, "rates": rates.tolist()}
        return Fitted(json.dumps(state).encode(), terms, {"params": task.params})

    def predict(self, state, inputs, encoding, objective):
        saved = json.loads(state)
        return np.array(saved["rates"])[inputs.codes[saved["column"]] + 1]
```

Then point to the folder, and use the engine by name:

```python
from modelling_toolkit import CompareModels, settings

settings.engines_dir = "my_engines"
by_region = ("one_way", {"column": "Region"})
CompareModels(train, {"by region": by_region, "glm": "glm"})
```

To set the folder once for every session, use the `MODELLING_TOOLKIT_ENGINES` environment variable.

## What to know

- **Edits take effect at the next fit or comparison,** without restarting Python. Every engine in the
  folder then refits, because any of them could share the code you changed.
- **Shared code** goes in a file that starts with an underscore. Use it with `from ._shared import x`.
- **In a notebook,** define the class in a cell and use it straight away. Only that cell is checked for
  edits, so keep what the class uses in the same cell, or pass `force=True`.
- **Libraries:** list the packages the engine uses, as in `libraries = ("scikit-learn",)`, and upgrading one refits.
- **Misspelt settings:** return the names that `params` may have from a method called `settings`, and
  any other name is refused before the fit starts.
- **[One-way effects](monotone.md)** work without any code, because predictions are corrected. If your engine can keep
  them itself, which is faster, set `keeps_directions = True` and follow `task.monotone`, a dictionary of features and
  1 or -1.
- **Saved models** hold the engine's name and not its code. Whoever loads one needs the same folder.
- **Never store a pickle in the state.** It would run code when loaded, and break between versions.
- **The code in the folder runs on your machine,** so only use a folder you trust.

`fit` gets the target per unit of exposure, with exposure as `task.weight`. For counts and classes it is on
its own scale, and otherwise divided by a typical size. The toolkit undoes that, and makes totals match for
counts and amounts. `Engine`, in `src/modelling_toolkit/models/engines/__init__.py`, lists the optional
settings. To average several fits with early stopping, subclass `Boosting`, as `xgb.py` in that folder does.
To add an engine to the toolkit itself, see the [developer guide](developing.md#extending-it).
