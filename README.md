# tim_utils

Common imports and utility functions for data-science / synthetic-data work:

| Module | Contents | Extra deps |
| --- | --- | --- |
| `tim_utils.utils` (alias `tim_utils.tim`) | misc helpers: `SpecScaler`, `find_nClusters`, `plotlyTrace`, `compress_rle`, `Nothing`, ... | plotly / torch for some helpers |
| `tim_utils.kde` | `KernelDensity` (scikit-learn KDE + `"nigh"` bandwidth rule + sampling for more kernels) | – |
| `tim_utils.copulas` | `Copula` (Gaussian, t, simplified vine) | matplotlib for `plot_*` |
| `tim_utils.forest_flow` | `ForestFlow` (Forest-Flow tabular generator, XGBoost flow matching) | xgboost (`forest` extra) for fitting |
| `tim_utils.gan` | `GAN`, `Generator`, `Discriminator` | torch (matplotlib for `plot_*`) |
| `tim_utils.syn_data` | synthetic-data evaluation: alpha-precision / beta-recall / authenticity metrics (`compute_metrics`, `OneClassLayer`, `compute_alpha_beta`); memorization check (`memorization_check`, `MemorizationReport`: distance to closest record vs held-out data, Gower-distance authenticity) | torch for the alpha / beta metrics; none for the memorization check |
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
| `torch` | torch | `tim_utils.gan`, the `tim_utils.syn_data` alpha / beta metrics, the `T` alias |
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
so run the [memorization check](#memorization-check) before sharing data
generated from confidential tables. For a fitted model,
`ff.memorization_check(X_train, synth, holdout=X_holdout)` calls
`tim_utils.syn_data.memorization_check` with the column types learned in `fit`
(including `cat_cols` / `bin_cols` given as numeric codes) and the label:

```python
from sklearn.model_selection import train_test_split

train, holdout = train_test_split(df, test_size=0.3, random_state=0)  # split *before* fitting
ff = forest_flow.ForestFlow(random_state=0).fit(train, y="target")
report = ff.memorization_check(train, ff.sample(len(train)), holdout=holdout)
```

With paper defaults on small tables (iris, diabetes) the closeness score was
about 0.85, with 40-70% near copies. On iris, `n_noise=10` brought it down to
about 0.65 and `max_depth=3` to 0.75, while `reg_lambda=1` did not help. On
iris (70/30 split, mean of 3 samples), paper defaults gave authenticity 0.09
vs 0.49 for held-out rows (closeness 0.87, 67% near copies); `n_noise=10` gave
0.29 (closeness 0.67), and `max_depth=3` gave 0.22 (closeness 0.77). Tune,
then check again. Models fitted with separate labels: pass `y=y_train`, and
pass the synthetic and held-out data as `(X, y)` tuples (as returned by
`sample`).

### Synthetic-data evaluation (`tim_utils.syn_data`)

- `compute_metrics(X, Y)` and `compute_alpha_beta(real, synth, emb_center)`:
  alpha-precision, beta-recall and authenticity after Alaa et al. (2022), from
  the authors' reference code (needs the `torch` extra).
- `memorization_check(train, synth, holdout)`: distance to closest record and
  a Gower-distance authenticity score, for the output of any generator. Needs
  numpy and pandas only (no torch, no xgboost); `import tim_utils.syn_data`
  does not import torch either.

#### Memorization check

`memorization_check(train, synth, holdout=holdout)` measures how close the
synthetic rows are to the training data. For every synthetic row it computes the
distance to the closest training record (DCR), then compares those distances
with the same distances for real held-out rows the generator never saw. Keep a
held-out split aside *before* training the generator:

```python
from sklearn.model_selection import train_test_split
from tim_utils.syn_data import memorization_check

train, holdout = train_test_split(df, test_size=0.3, random_state=0)
synth = my_generator.fit(train).sample(len(train))   # any generator; DataFrames or arrays

report = memorization_check(train, synth, holdout=holdout)   # cat_cols=[...] for codes in numeric arrays
print(report)                 # table of DCR quantiles + the numbers below
report.closeness_score        # P(synthetic DCR < held-out DCR): 0.5 = like unseen real rows, 1 = copies
report.exact_share_synthetic, report.exact_share_reference   # share of rows identical to a training row
report.near_share_synthetic   # share below the held-out 5% DCR quantile (about 0.05 if fine)
report.authenticity, report.authenticity_reference   # Alaa et al. (2022) authenticity, synthetic vs held-out
train.iloc[report.nearest_index[report.dcr_synthetic == 0]]  # the training rows that were copied
synth[~report.authentic]      # synthetic rows flagged as unauthentic
```

- **Distance:** Gower, i.e. the mean over columns of `|a - b| / range` for
  numeric columns (training range, capped at 1) and of 0 / 1 for match /
  mismatch for categorical, object, string and bool columns (and any listed in
  `cat_cols`). Include a label column like any other column. Cells missing in
  either row are skipped. Many generators (ForestFlow among them) never
  generate missing values, so if the reference rows have some and the
  synthetic rows have none, each synthetic row first takes the missingness
  pattern of a random reference row (`match_missing=True`). Otherwise the
  comparison would be biased.
- **Reading it:** a closeness score near 0.5, an exact-copy share no higher than
  the held-out one, and a near-copy share near 5% are what an independent
  sample from the same population gives. Clearly higher values mean that
  synthetic rows reproduce training records (see the
  [Forest-Flow](#forest-flow) section for numbers from that generator).
- **Authenticity** (Alaa et al. 2022, "How Faithful is your Synthetic Data?",
  Sec. 3.2.2) uses the same distances, so different generators can be compared
  on it directly. A synthetic row whose closest training record is `i*` is
  *unauthentic* if it is at least as close to `i*` as `i*` is to its own
  closest other training record (ties count as unauthentic, as in the paper).
  `authenticity` is the share of authentic synthetic rows, and
  `authenticity_reference` is the same score for the held-out rows.
  - **Reading it:** higher is better and copies score 0, but an independent
    sample does *not* score 1. A fresh real row is often closer to its nearest
    training record than that record is to its neighbours: about 0.4 in
    simulations with mixed columns, and 0.49 for held-out iris rows. Discrete
    columns and missing values (more exact matches, i.e. ties) lower it
    further. So compare `authenticity` with `authenticity_reference`, not with
    1. Their ratio roughly estimates the share of synthetic rows that are not
    copies: half copies gave half the reference value in simulations. With a
    few hundred rows, differences of about ±0.1 are noise.
  - **Differences from the paper:** the paper measures distances in the
    embedding of a one-class neural network fitted to the training data. Here
    they are Gower distances on the raw columns: nothing is fitted, and
    categorical and missing values are handled directly, but every column
    weighs the same. The distance between training records skips cells
    missing in either record, like every other distance here. Synthetic rows
    are masked as above, so both sides of the comparison involve rows with
    real missingness patterns.
  - **Relation to the `authenticity` of `compute_metrics` / `compute_alpha_beta`:**
    that score is unchanged and still returned by those functions. It follows
    the authors' reference code: Euclidean nearest neighbours on the numeric
    arrays passed in, with the rule evaluated per *real* row and its nearest
    synthetic row, and no held-out reference. For `compute_alpha_beta` the
    arrays are meant to be one-class embeddings, as in the paper.
    `compute_metrics` fits a one-class network (`OneClassLayer`), but only
    for alpha-precision and beta-recall: its authenticity is computed on `X`
    and `Y` as given. The Gower score here (raw columns, per synthetic row,
    next to a held-out reference) is a different number on a different
    distance; the two are not comparable.
- **Without `holdout`**, each training row's distance to its closest *other*
  training row is the reference (leave-one-out). It approximates a held-out
  split for i.i.d. rows, but is too lenient if the training data contain
  duplicated records. Use a real held-out split when you can. The
  authenticity reference then treats each training row `i` as if it came from
  a generator trained without it. Its closest other record `i*` is compared
  with the distance from `i*` to the rest of the training data, leaving out
  both `i` and `i*`. The synthetic `authenticity` itself does not depend on
  the reference rows.
- Column kinds come from the DataFrame dtypes; for numpy input (or numeric
  category codes) name the categorical columns with `cat_cols`. ForestFlow
  models can use `ff.memorization_check`, which passes the fitted column types
  and label for you (see [Forest-Flow](#forest-flow)).

This is a sanity check against copying, not a privacy guarantee: it does not
measure membership- or attribute-inference risk, and a few memorized outliers
can hide in aggregate numbers.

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
