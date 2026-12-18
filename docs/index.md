# Neighbors
[![Build Status](https://github.com/cosanlab/neighbors/actions/workflows/tests_and_docs.yml/badge.svg)](https://github.com/cosanlab/neighbors/actions/workflows/tests_and_docs.yml)
[![Coverage Status](https://coveralls.io/repos/github/cosanlab/neighbors/badge.svg?branch=master)](https://coveralls.io/github/cosanlab/neighbors?branch=master)
![Python Versions](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)
![Platforms](https://img.shields.io/badge/platform-linux%20%7C%20osx%20%7C%20win-blue)  

**A Python package for collaborative filtering on social and emotion datasets**

## Installation

1. Pip (official releases): `pip install neighbors`
2. Github (bleeding edge): `pip install git+https://github.com/cosanlab/neighbors.git`

## Getting started

The best way to learn how to use the package is by checking out the 3 usage tutorials on working with [dense](https://cosanlab.github.io/neighbors/examples/dense-data), [sparse](https://cosanlab.github.io/neighbors/examples/sparse-data), and [time-series](https://cosanlab.github.io/neighbors/examples/timeseries-data). For more detailed usage on specific function arguments and model parameters check out the API reference on the left. The [model guides](models/nnmf_sgd.md) describe how `NNMF_sgd`, `BPMF` and `BPTF` work and how to choose their settings. 

### Quick Demo Usage

```python  
from neighbors.models import NNMF_sgd
from neighbors.utils import (
    create_user_item_matrix,
    estimate_performance,
    tune_hyperparameters,
)

# Assuming data is 3 column pandas df with 'User', 'Item', 'Rating'
# convert it to a (possibly sparse) user x item matrix
mat = create_user_item_matrix(df)

# Initialize a model
model = NNMF_sgd(mat)

# Fit
model.fit()

# If data are time-series optionally fit model using dilation
# to leverage auto-correlation and improve performance
model.fit(dilate_by_nsamples=60)

# Or with a penalty on how quickly predictions change over time
model.fit(temporal_reg=1000)

# Visualize results
model.plot_predictions()

# Estimate algorithm performance using
# Repeated refitting with random masking (dense data)
# Or cross-validation (sparse data)
group_results, user_results = estimate_performance(NNMF_sgd, mat)

# Choose .fit() arguments, e.g. regularization, by held-out error
out = tune_hyperparameters(NNMF_sgd, mat, {"user_fact_reg": [0, 0.05, 0.1]})
model.fit(**out["best_params"])
```


## Algorithms

Currently supported algorithms include:  

- `Mean` - a baseline model
- `KNN` - k-nearest neighbors
- `NNMF_mult` - non-negative matrix factorization trained via multiplicative updating
- `NNMF_sgd` - non-negative matrix factorization trained via stochastic gradient descent, with optional regularization, bias terms, and a temporal penalty for time-series data ([guide](models/nnmf_sgd.md))
- `BPMF` - Bayesian probabilistic matrix factorization trained via Gibbs sampling, which needs no regularization tuning and returns an uncertainty estimate for every prediction
- `BPTF` - Bayesian probabilistic tensor factorization for users x items x contexts data, e.g. the same users rating the same items on several scales

By default both `NNMF` models clip their predictions to the range of the observed ratings, since matrix factorization (and especially the unconstrained bias terms in `NNMF_sgd`) can otherwise produce predictions outside that range (e.g. negative values despite all-positive ratings). This is the same approach the [Surprise](https://surpriselib.com/) package takes when making predictions, and can be disabled with `.fit(clip_predictions=False)`. If the observed ratings don't span the full rating scale (e.g. no one used the top of a 1-5 scale), pass the scale explicitly with `.fit(clip_range=(1, 5))`.
