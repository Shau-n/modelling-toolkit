# Your own engines

> **Experimental, and mostly written by AI with limited human review.** Check anything you rely on. See the
> [warning in the README](../README.md).

An engine is a type of model, such as `glm` or `xgboost`. You can write your own in a file, in a folder outside the
toolkit. It then works everywhere a built-in engine does. The file stays private to you, and updating the toolkit does not
change it.

**Use only a folder you trust,** because the code in it runs on your machine.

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

1. Save this file as `my_engines/one_way.py`. It gives each level of one column its own rate. A level with little data is
   pulled towards the average, which actuaries call credibility.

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

2. Set the folder, then use the engine by name:

   ```python
   from modelling_toolkit import CompareModels, settings

   settings.engines_dir = "my_engines"
   by_region = ("one_way", {"column": "Region"})
   CompareModels(train, {"by region": by_region, "glm": "glm"})
   ```

To set the folder once for every session, use the `MODELLING_TOOLKIT_ENGINES` environment variable.

## What to know

**Using it:**

- **Edits take effect at the next fit or comparison,** without restarting Python. Every engine in the folder is then fitted
  again, because any of them could share the code you changed.
- **In a notebook,** define the class in a cell and use it straight away. Only that cell is checked for edits. So keep what
  the class uses in the same cell, or pass `force=True`.
- **Saved models** hold the engine's name, not its code. Whoever loads one needs the same folder.

**Writing it:**

- **`fit` gets the target per unit of exposure,** and exposure as `task.weight`. Exposure is how much each row counts for,
  such as years insured. Counts and classes keep their own scale. Other targets are divided by a typical size. The toolkit
  reverses this afterwards. For counts and amounts, it also makes total expected match total actual.
- **Shared code** goes in a file whose name starts with an underscore. Use it with `from ._shared import x`.
- **List the packages the engine uses,** as in `libraries = ("scikit-learn",)`. Upgrading one then fits the engine again.
- **To catch misspelt settings,** add a method called `settings` that returns the names allowed in `params`. Any other name
  is refused before the fit starts.
- **[One-way effects](monotone.md)** work without any code, because predictions are corrected. Your engine may be able to
  keep directions itself, which is faster. If so, set `keeps_directions = True` and follow `task.monotone`. This is a
  dictionary of features, with 1 for increasing and -1 for decreasing.
- **Never store a pickle in the state.** A pickle is a saved Python object. It can run code when it is loaded, and it often
  fails with a different version of Python or a package.
- **To average several fits with early stopping,** subclass `Boosting`. For an example, see `xgb.py` in
  `src/modelling_toolkit/models/engines/`.
- **Other optional settings** are listed in `Engine`, in `src/modelling_toolkit/models/engines/__init__.py`.

To add an engine to the toolkit itself, see the [developer guide](developing.md#extending-it).
