# tim_utils

Common imports and utility functions for data-science / synthetic-data work:

| Module | Contents | Extra deps |
| --- | --- | --- |
| `tim_utils.utils` (alias `tim_utils.tim`) | misc helpers: `SpecScaler`, `find_nClusters`, `plotlyTrace`, `compress_rle`, `Nothing`, ... | plotly / torch for some helpers |
| `tim_utils.kde` | `KernelDensity` (scikit-learn KDE + `"nigh"` bandwidth rule + per-dimension bandwidths + sampling for more kernels) | – |
| `tim_utils.copulas` | `Copula` (Gaussian, t, simplified vine) | matplotlib for `plot_*` |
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

# with optional extras: torch, plot (matplotlib + plotly), io (pyarrow + joblib), or all
pip install "tim_utils[all] @ git+https://github.com/matthew-nigh/tim_utils"
```

### From a local clone

```bash
git clone https://github.com/matthew-nigh/tim_utils && cd tim_utils

pip install .                 # core only
pip install ".[all]"          # everything (same packages as the old 0.1.x install)
pip install ".[torch,plot]"   # pick extras: torch, plot, io (combine with commas)

pip install -e ".[all]"       # editable: edits in the clone take effect without reinstalling
pip install -e ".[dev]"       # editable + all extras + pytest and build, for development
pytest
```

| Extra | Installs | Needed for |
| --- | --- | --- |
| `torch` | torch | `tim_utils.gan`, `tim_utils.syn_data`, the `T` alias |
| `plot` | matplotlib, plotly | `plot_*` methods, `utils.set_plt`, the `plt` and `go` aliases |
| `io` | pyarrow, joblib | the `pq` and `joblib` aliases, parquet files |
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

`KernelDensity` stores the fitted data as float64, as scikit-learn does.
`bandwidth` can also be an array with one positive value per feature (an
anisotropic kernel). `score_samples` and `sample` both use that per-dimension
kernel, so they agree.

**Moved: `KernelDensity.nigh_bandwidth()`** has been removed from `tim_utils`
and moved to [matthew-nigh/nigh-bandwidth](https://github.com/matthew-nigh/nigh-bandwidth)
for testing. Calling it now raises `NotImplementedError` with a message
pointing to that repository. The `bandwidth="nigh"` rule is a separate feature
and is still available.

The historical convenience namespace still works. `import tim_utils` is cheap:
libraries are imported lazily the first time a name is used, so torch, plotly
and pyarrow are only loaded if you touch them.

```python
import tim_utils
tim_utils.np, tim_utils.pd, tim_utils.T          # numpy, pandas, torch (lazy)

from tim_utils import *                          # np, pd, scipy, sklearn, T, plt, go, pq, joblib, tim, os, re, ...
gan = tim.GAN(features=3)                        # torch extra required
```

`from tim_utils import *` exports the same names as before and imports every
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
