# tim_utils

Common imports and utility functions for data-science / synthetic-data work:

| Module | Contents | Extra deps |
| --- | --- | --- |
| `tim_utils.utils` (alias `tim_utils.tim`) | misc helpers: `SpecScaler`, `find_nClusters`, `plotlyTrace`, `compress_rle`, `Nothing`, ... | plotly / torch for some helpers |
| `tim_utils.kde` | `KernelDensity` (scikit-learn KDE + `"nigh"` bandwidth rule + sampling for more kernels) | – |
| `tim_utils.copulas` | `Copula` (Gaussian, t, simplified vine) | matplotlib for `plot_*` |
| `tim_utils.gan` | `GAN`, `Generator`, `Discriminator` | torch (matplotlib for `plot_*`) |
| `tim_utils.syn_data` | alpha-precision / beta-recall / authenticity metrics (`compute_metrics`, `OneClassLayer`) | torch |
| `tim_utils.scipy_patches` | `patch_beta_fitstart()` (opt-in SciPy monkey-patch) | – |

## Installation

Requires Python >= 3.9.

```bash
# core only (numpy, scipy, pandas, scikit-learn)
pip install "git+https://github.com/matthew-nigh/tim_utils"

# with optional extras: torch, plot (matplotlib + plotly), io (pyarrow + joblib), or all
pip install "tim_utils[all] @ git+https://github.com/matthew-nigh/tim_utils"

# development (editable, with tests)
git clone https://github.com/matthew-nigh/tim_utils && cd tim_utils
pip install -e ".[dev]"
pytest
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

Example scripts are in [`examples/`](examples/) (`python examples/copula_demo.py`).
