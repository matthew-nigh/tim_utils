# tim_utils

Common imports and utility functions for data-science / synthetic-data work:

| Module | Contents | Extra deps |
| --- | --- | --- |
| `tim_utils.utils` (alias `tim_utils.tim`) | misc helpers: `SpecScaler`, `find_nClusters`, `plotlyTrace`, `compress_rle`, `Nothing`, ... | plotly / torch for some helpers |
| `tim_utils.kde` | `KernelDensity` (scikit-learn KDE + `"nigh"` bandwidth rule + sampling for more kernels) | – |
| `tim_utils.copulas` | `Copula` (Gaussian, t, simplified vine) | matplotlib for `plot_*` |
| `tim_utils.forest_flow` | `ForestFlow` (Forest-Flow tabular generator, XGBoost flow matching) | xgboost (`forest` extra) |
| `tim_utils.gan` | `GAN`, `Generator`, `Discriminator` | torch (matplotlib for `plot_*`) |
| `tim_utils.syn_data` | alpha-precision / beta-recall / authenticity metrics (`compute_metrics`, `OneClassLayer`) | torch |
| `tim_utils.scipy_patches` | `patch_beta_fitstart()` (opt-in SciPy monkey-patch) | – |

## Installation

Requires Python >= 3.9.

If an older version of `tim_utils` is already installed (0.1.x, from `setup.py`),
uninstall it first. Files were renamed or removed in 0.2.0, and leftovers from
the old install can shadow the new modules:

```bash
pip uninstall tim_utils
```

### From GitHub

```bash
# core only (numpy, scipy, pandas, scikit-learn)
pip install "git+https://github.com/matthew-nigh/tim_utils"

# with optional extras: torch, plot (matplotlib + plotly), io (pyarrow + joblib), forest (xgboost), or all
pip install "tim_utils[all] @ git+https://github.com/matthew-nigh/tim_utils"
```

### From a local clone

```bash
git clone https://github.com/matthew-nigh/tim_utils && cd tim_utils

pip install .                 # core only
pip install ".[all]"          # everything (the old 0.1.x packages plus xgboost)
pip install ".[torch,plot]"   # pick extras: torch, plot, io, forest (combine with commas)

pip install -e ".[all]"       # editable: edits in the clone take effect without reinstalling
pip install -e ".[dev]"       # editable + all extras + pytest and build, for development
pytest
```

| Extra | Installs | Needed for |
| --- | --- | --- |
| `torch` | torch | `tim_utils.gan`, `tim_utils.syn_data`, the `T` alias |
| `plot` | matplotlib, plotly | `plot_*` methods, `utils.set_plt`, the `plt` and `go` aliases |
| `io` | pyarrow, joblib | the `pq` and `joblib` aliases, parquet files |
| `forest` | xgboost | `tim_utils.forest_flow.ForestFlow` |
| `all` | all of the above | |
| `dev` | `all` + pytest + build | running the tests |

**Editable installs and linters.** By default `pip install -e .` uses an import
hook that pyright / Pylance can't follow, so the linter reports
`Import "tim_utils" could not be resolved` unless the repository itself is open
as the workspace. To fix it, install in compat mode:

```bash
pip install -e ".[dev]" --config-settings editable_mode=compat
```

## Usage

```python
import numpy as np
from tim_utils.kde import KernelDensity
from tim_utils.copulas import Copula

X = np.random.default_rng(0).normal(size=(200, 2))
kde = KernelDensity(bandwidth="scott").fit(X)
log_dens = kde.score_samples(X[:5])
samples = kde.sample(10, random_state=0)

synthetic = Copula("gaussian").fit(X).sample(100, random_state=0)
```

### Forest-Flow

`ForestFlow` generates synthetic tabular data with Forest-Flow (Jolicoeur-Martineau,
Fatras & Kachman, *Generating and Imputing Tabular Data via Diffusion and
Flow-based Gradient-Boosted Trees*, AISTATS 2024): conditional flow matching in
which one XGBoost regressor per noise level learns the vector field from noise
to data. It is a reimplementation that follows the official
[ForestDiffusion](https://github.com/SamsungSAILMontreal/ForestDiffusion)
package (`diffusion_type="flow"`); it does not depend on that package.

- Mixed types: categoricals are dummy-encoded and decoded to the nearest category,
  integer / binary columns are rounded and clipped to their training range.
  Column kinds are detected from DataFrame dtypes, or set with `cat_cols`,
  `int_cols`, `bin_cols`.
- Missing values in the training data are allowed (handled natively by XGBoost).
- Labels: `fit(X, y)` trains one set of models per class. Labels are sampled
  with their training frequencies, or fixed via `sample(y=...)`.
- DataFrame in, DataFrame out (same columns and dtypes); numpy in, numpy out.

Needs the `forest` extra (`pip install "tim_utils[forest]"`). xgboost is only
imported when `fit` is called.

```python
from tim_utils import *                      # forest_flow is part of the star import
from sklearn.datasets import load_iris

df = load_iris(as_frame=True).frame
df["target"] = df["target"].map(dict(enumerate(["setosa", "versicolor", "virginica"])))

ff = forest_flow.ForestFlow(random_state=0).fit(df, y="target")   # one model set per class
synth = ff.sample(500)                       # DataFrame with the same columns and dtypes
```

Defaults follow the paper: `n_t=50` noise levels, `n_noise=100` noise draws
per row, 100 trees of depth 7, no L1/L2 penalty. Training cost and memory grow
with `n_noise * n_rows * n_columns`; lower `n_noise` for large tables, and
`n_jobs` controls how many models train in parallel. The trees are unregularised,
so check how close the synthetic rows are to real ones (e.g. distance to closest
record) before sharing data generated from confidential tables.

### Convenience namespace

The historical convenience namespace still works. `import tim_utils` is cheap:
libraries are imported lazily the first time a name is used, so torch, plotly
and pyarrow are only loaded if you touch them.

```python
import tim_utils
tim_utils.np, tim_utils.pd, tim_utils.T          # numpy, pandas, torch (lazy)

from tim_utils import *                          # np, pd, scipy, sklearn, T, plt, go, pq, joblib, tim, forest_flow, os, re, ...
gan = tim.GAN(features=3)                        # torch extra required
```

`from tim_utils import *` exports the same names as before (plus `forest_flow`) and imports every
library in that list that is installed; libraries from extras you did not
install are skipped.

### Linters and type checkers

Because the names above are loaded lazily, the package ships type stubs
(`tim_utils/__init__.pyi`, `tim_utils/syn_data/__init__.pyi`,
`tim_utils/scipy.pyi`) and a `py.typed` marker so that pyright / Pylance and
mypy still see them, including after `from tim_utils import *`. Notes:

- Optional libraries are always declared. If, say, torch is not installed, `T`
  shows up with an unknown type rather than as an error.
- Pyright warns about any wildcard import from an installed library
  (`reportWildcardImportFromLibrary`). Disable that rule in your
  `pyrightconfig.json` / VS Code settings if you rely on `from tim_utils import *`.
- `from tim_utils.scipy import ...` (backward-compatible alias) gives a
  `reportMissingModuleSource` warning. Use `tim_utils.scipy_patches` instead.
- With an editable install, use compat mode (see [Installation](#installation))
  or open the repository as the workspace, so Pylance can find the package.

Example scripts are in [`examples/`](examples/) (`python examples/copula_demo.py`).
