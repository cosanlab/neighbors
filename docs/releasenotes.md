# Release Notes

## Unreleased
- `NNMF_sgd.fit()` accepts a new `use_bias` argument. With `use_bias=False` the mean rating and the per-user and per-item offsets are left out, so predictions are just the product of the non-negative factors: a plain non-negative matrix factorization trained with SGD ([#52](https://github.com/cosanlab/neighbors/issues/52)). The default `use_bias=True` keeps the bias terms
- `NNMF_sgd.fit()` accepts a new `temporal_reg` argument for time-series data. It penalizes changes in the item factors (and item biases) between neighbouring time-points, as an alternative to `dilate_by_nsamples` that does not create extra training data and that also fills in time-points no user rated. The amount of smoothing is set by the value passed and is not learned; `BPMF(temporal_order=...)` remains the option that learns it. `temporal_order=2` penalizes changes in the rate of change instead, which keeps steady trends
- `NNMF_sgd.fit()` accepts a new `validation_fraction` argument for early stopping. That share of the observed ratings is set aside to find how many iterations to train for before the model starts fitting noise, and the model is then refit on all of the observed ratings for that many iterations. The result is in `.best_iteration` and `.validation_history`. On the Jolly et al. (2022) picture ratings this lowered held-out error by 13% at the default settings. It is off by default
- `NNMF_sgd` and `NNMF_mult` give users and items that have no observed ratings the average of the other users' (or items') factors. Before, `NNMF_sgd` left them with their random starting values and `NNMF_mult` set them to zero, which predicted the lowest observed rating
- `.fit()` on every model warns about arguments it does not have, such as a misspelled name, instead of ignoring them silently
- `split_train_test` builds its folds with array operations instead of a Python loop over every cell. Folds are identical for a given `random_state`. On MovieLens 100k five folds take 0.04 seconds instead of 175, which speeds up `estimate_performance` and `tune_hyperparameters` on sparse data by the same amount
- New `tune_hyperparameters` utility chooses `.fit()` arguments such as regularization strengths, `temporal_reg`, or `dilate_by_nsamples` by held-out error over a grid of candidate values. It splits data the same way as `estimate_performance`, and `nested=True` adds nested cross-validation for an estimate of out-of-sample performance that is not biased by the selection
- `NNMF_sgd` trains roughly 4-8x faster. The training loop was rewritten to avoid allocating temporary arrays for every rating and to keep each item's factors contiguous in memory
- Fixes to how `NNMF_sgd` is trained. **Note:** `NNMF_sgd` results will differ from previous versions
    - The item factor update used the user factor that had just been updated, rather than its value before the update as in Funk SVD and [Surprise](https://surpriselib.com/). This made training diverge at learning rates only slightly above the default on some datasets
    - Non-negativity was only enforced once per pass over the training data, so factors could be negative while training. It is now enforced after every update
    - The global bias was the mean of the item means, which gives a rating more weight the fewer ratings its item has. It is now the mean of the observed ratings
    - A mask whose rows or columns were ordered differently to the data's was aligned by label when masking the data but by position when training, so training read missing values and stopped with `.error_is_nan = True`. Training cells are now always taken from the masked data
    - A diverged fit was not always flagged. Factors that overflowed during the last updates of a fit, or errors that became infinite rather than NaN, left `.error_is_nan` as `False`. Both are now caught. After a diverged fit `.error_history` only holds the iterations that completed, instead of being padded with zeros
    - `n_iterations` below 1 and `n_factors` below 1 now raise an error instead of returning an untrained model marked as fit
    - The error that the convergence check is based on was accumulated while the factors were still changing during a pass, so it did not describe any one state of the model. It is now computed from the model as it stands after each pass, and training stops once it has changed by less than `tol` on `patience` (default 5) passes in a row instead of the first time
- `n_factors` larger than the smaller of the number of users and items is now rejected by every factorization model. The check was meant to do this but only rejected values larger than both
- Fixes to `NNMF_mult` input handling: `float32` and integer data no longer fail to compile, data with no observed ratings and `n_iterations` below 1 raise a `ValueError`, and negative ratings or `eps <= 0` are rejected because they can make the factors negative or NaN
- Fix held-out ratings influencing when `NNMF_sgd` and `NNMF_mult` stop training. The training error that the convergence check is based on was normalized by the range of *all* the data, including ratings held out by the mask. It is now normalized by the range of the observed ratings, so `.error_history` values and the number of iterations run can change slightly
- Correct the `NNMF_sgd` documentation: the defaults are `n_iterations=1000` and `tol=1e-6`, and `random_state` controls the order ratings are visited in during training as well as the initialization

## 0.3.0
- New `BPMF` model: Bayesian probabilistic matrix factorization ([Salakhutdinov & Mnih, 2008](https://www.cs.toronto.edu/~amnih/papers/bpmf.pdf)) trained via Gibbs sampling. It has no regularization hyper-parameters and provides per-prediction uncertainty through `.posterior_std`, `.predictive_std`, and `.prediction_interval()`
- `BPMF.fit()` options: `temporal_order` puts a learned smoothness prior over time-points for time-series data, as an alternative to dilation that keeps the uncertainty estimates calibrated; `user_noise` learns a separate noise level for every user, available afterwards in `.user_noise_std`
- `BPMF.slow_features()` summarizes a time-series fit as time courses ordered from slowest to fastest changing, with a timescale for each component and each user
- New `BPTF` model: Bayesian probabilistic tensor factorization for users x items x contexts data, passed as a dictionary of users x items dataframes. `temporal_order` is available here too, for several measures rated over the same time-points
- `BPMF` and `BPTF` run 4 independent chains by default (`fit(n_chains=...)`) and pool them into one posterior. On sparse or spiky data a single chain can get stuck in one of several modes, and pooling chains improves accuracy and interval calibration where running longer does not. `.rhat` reports, for every prediction, how far the chains disagree
- New [model guides](models/bpmf.md) for `BPMF` and `BPTF` describing the models, the math, and how to use them
- Fix `KNN` raising `TypeError` on integer ratings when at least one item was rated by every user

## 0.2.1
- `NNMF_mult` and `NNMF_sgd` `.fit()` accept a new `clip_range=(min, max)` argument to clip predictions to an explicit rating scale instead of the observed min/max, which matters when the observed ratings don't span the full scale
- Fix `NNMF_mult` treating missing (held-out) entries as observed zeros during multiplicative updating. Only the numerators of the update were masked; the denominators used the full reconstruction, so the model was also fitting the zeros in place of missing values and dragging held-out predictions toward zero. Both denominators now use the masked reconstruction following [Zhu (2016)](https://arxiv.org/pdf/1612.06037.pdf), and the training error is computed over observed entries only. **Note:** `NNMF_mult` results will differ (substantially more accurate on held-out data) from previous versions
- Fix `NNMF_mult` and `NNMF_sgd` prediction clipping using the *dilated* training data to compute the rating range when fit with `dilate_by_nsamples`. Dilation averages neighbouring ratings, which shrinks the range and truncated legitimate predictions near the ends of the rating scale. Clip bounds now always come from the raw observed ratings

## 0.2.0
- `NNMF_mult` and `NNMF_sgd` now clip predictions to the observed rating range by default (disable with `fit(clip_predictions=False)`), preventing out-of-range predictions such as negative values caused by unconstrained bias terms ([#47](https://github.com/cosanlab/neighbors/issues/47)). This is the same approach the [Surprise](https://surpriselib.com/) package takes when making predictions
- Fix `estimate_performance` failing with `KeyError: 'user'` when the input dataframe's index was not named exactly "User" ([#38](https://github.com/cosanlab/neighbors/issues/38))
- Center temporal dilation kernels on each observed sample and average (rather than sum) overlapping dilations ([#41](https://github.com/cosanlab/neighbors/issues/41)). **Note:** models fit with `dilate_by_nsamples` will produce numerically different (more accurate) results than previous versions
- Detect and halt SGD training when predictions diverge to NaN, exposed via a new `.error_is_nan` model attribute ([#42](https://github.com/cosanlab/neighbors/issues/42))
- Fix splitting/combining datasets with mixed or non-string column and index names ([#34](https://github.com/cosanlab/neighbors/issues/34), [#36](https://github.com/cosanlab/neighbors/issues/36))
- Support modern numpy (>=1.26) and pandas (>=2.1, including 3.x)
- **Drop support for Python < 3.11**; tested on Python 3.11-3.14
- Modernized tooling: `uv` + `pyproject.toml` for packaging and environments (replacing `setup.py` and requirements files) and `ruff` for linting/formatting (replacing `black` and `pycodestyle`)

## 0.1.0
- **Official pypi public release**
- Package rename

## 0.0.4
- standardize codebase with `black`
- **complete API rewrite**
- new `estimate_performance` function
- all new tests with `pytest` fixtures
- new docs site with `mkdocs`

## 0.0.3
- Fix dilation and convolution issues
- Update tests
- Drop support for Python 2

## 0.0.2
- Fixed pandas `.apply` bug
- Faster `create_sub_by_item_matrix`

## 0.0.1
- Initial internal release