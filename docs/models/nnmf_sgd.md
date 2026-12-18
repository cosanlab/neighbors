# Non-negative matrix factorization by gradient descent (`NNMF_sgd`)

`NNMF_sgd` describes every user and every item with a small set of non-negative numbers (factors) and predicts a rating from how well a user's factors match an item's. It is trained by stochastic gradient descent: it visits the observed ratings one at a time and nudges the factors to reduce the error on each.

Compared with the other factorization models in the package:

- Unlike `NNMF_mult` it supports **regularization**, **bias terms**, and a **temporal penalty** for time-series data.
- Unlike [`BPMF`](bpmf.md) it returns a single best estimate with no uncertainty, and its regularization has to be chosen rather than being learned. In exchange a fit takes a fraction of a second where `BPMF` can take a minute.

The model follows the biased matrix factorization popularized by [Funk (2006)](#references) and [Koren, Bell & Volinsky (2009)](#references), with factors constrained to be non-negative.

## How it works

### The model

Each user $i$ has a vector $\mathbf{u}_i \in \mathbb{R}^d$ and each item $j$ has a vector $\mathbf{v}_j \in \mathbb{R}^d$, where $d$ is the number of factors and every entry is non-negative. A predicted rating is their inner product plus three bias terms:

$$
\hat{r}_{ij} = \mu + b_i + c_j + \mathbf{u}_i^\top \mathbf{v}_j, \qquad \mathbf{u}_i \ge 0,\; \mathbf{v}_j \ge 0
$$

Here $\mu$ is the mean of the observed ratings, $b_i$ says how much higher or lower than average user $i$ rates, and $c_j$ does the same for item $j$. The bias terms can be negative. With them, the factors only have to explain what is left over once each user's and item's overall level is accounted for.

With `fit(use_bias=False)` the three bias terms are removed and the model is a plain non-negative factorization:

$$
\hat{r}_{ij} = \mathbf{u}_i^\top \mathbf{v}_j
$$

This is the same model as `NNMF_mult`, and the only setting in which non-negative factors guarantee non-negative predictions. It is the one to use when the factors themselves are of interest, since they then carry everything the model knows, including each user's overall level.

### Fitting

For an observed rating with error $e_{ij} = r_{ij} - \hat{r}_{ij}$, the loss being reduced is the squared error plus a penalty on the size of the parameters involved:

$$
\tfrac{1}{2} e_{ij}^2
+ \tfrac{\lambda_U}{2} \lVert \mathbf{u}_i \rVert^2
+ \tfrac{\lambda_V}{2} \lVert \mathbf{v}_j \rVert^2
+ \tfrac{\lambda_b}{2} b_i^2
+ \tfrac{\lambda_c}{2} c_j^2
$$

The four penalty strengths are the `user_fact_reg`, `item_fact_reg`, `user_bias_reg` and `item_bias_reg` arguments. Each pass visits every observed rating once, in a new random order, and for each one takes a small step of size $\eta$ (`learning_rate`) downhill:

$$
\begin{aligned}
b_i &\leftarrow b_i + \eta \left(e_{ij} - \lambda_b\, b_i\right) \\
c_j &\leftarrow c_j + \eta \left(e_{ij} - \lambda_c\, c_j\right) \\
\mathbf{u}_i &\leftarrow \max\!\left(0,\; \mathbf{u}_i + \eta \left(e_{ij}\, \mathbf{v}_j - \lambda_U\, \mathbf{u}_i\right)\right) \\
\mathbf{v}_j &\leftarrow \max\!\left(0,\; \mathbf{v}_j + \eta \left(e_{ij}\, \mathbf{u}_i - \lambda_V\, \mathbf{v}_j\right)\right)
\end{aligned}
$$

Two details matter. The two factor updates both use the values from *before* the update, as in Funk's original method. And the $\max(0, \cdot)$ is applied after every update, so the factors are non-negative throughout training and not only at the end.

Because the penalty is applied once per rating, a user or item with many ratings is regularized more in total than one with few. This is the usual convention for this family of models.

### Stopping

After each pass the root mean squared training error is divided by the range of the observed ratings. Training stops when this normalized error changes by less than `tol` from one pass to the next, or after `n_iterations` passes. The error history is available afterwards in `.error_history` and can be plotted with `.plot_learning()`.

If the learning rate is too large for the scale of the ratings, the factors can grow without bound. This is detected and the fit stops with `.error_is_nan = True`; lower `learning_rate` and refit.

### Time-series data: a temporal penalty

When the items are consecutive time-points, such as continuous ratings of a film, neighbouring columns should have similar factors. `fit(temporal_reg=...)` adds a penalty on how much the item vectors (and item biases) change from one time-point to the next, in the spirit of temporally regularized factorization ([Yu, Rao & Dhillon, 2016](#references)):

$$
\tfrac{\lambda_T}{2} \sum_{t} \lVert \mathbf{v}_t - \mathbf{v}_{t-1} \rVert^2
$$

It is applied once at the end of each pass, to all time-points together, by replacing the item vectors with the trajectory closest to the current one once changes between neighbours are penalized. Writing $\mathbf{V}$ for the matrix whose rows are the item vectors and $\mathbf{K}$ for the matrix that takes second differences over time, the new trajectory solves

$$
\left(\mathbf{I} + \eta \lambda_T \mathbf{K}\right) \mathbf{V}_{\text{new}} = \mathbf{V}
$$

Each time-point is tied only to its two neighbours, so this is a tridiagonal system that is solved exactly in one forward and one backward sweep over time. Three properties follow from doing it this way instead of adding the penalty to the per-rating updates:

- **Time-points nobody rated are filled in.** The per-rating updates never touch them. The smoothing step sets their factors by interpolating between their neighbours.
- **It is stable at any strength.** A plain gradient step on the penalty diverges once $\eta \lambda_T$ is large; the exact solve does not.
- **Factors stay non-negative.** Every new value is a weighted average of old ones.

## Usage

```python
import numpy as np
import pandas as pd
from neighbors import NNMF_sgd

# Simulated ratings on a 0-100 scale: 50 users x 100 items
rng = np.random.default_rng(0)
ratings = 50 + 10 * rng.normal(size=(50, 3)) @ rng.normal(size=(3, 100))
data = pd.DataFrame(np.clip(ratings + rng.normal(scale=5, size=ratings.shape), 0, 100))

# Hold out half of each user's ratings so there is something to predict
model = NNMF_sgd(data, n_mask_items=0.5, random_state=0)
model.fit(n_factors=5, user_fact_reg=0.05, item_fact_reg=0.05)

model.predictions            # users x items dataframe
model.summary(dataset="missing")
model.user_vecs              # users x factors
model.item_vecs              # factors x items
```

The arguments that matter:

- `n_factors`: defaults to all factors (the smaller of the number of users and items). Without regularization, more factors than the data support will overfit.
- `user_fact_reg`, `item_fact_reg`, `user_bias_reg`, `item_bias_reg`: regularization strengths. **All default to 0**, which is rarely the best choice on sparse data; see [Choosing hyper-parameters](#choosing-hyper-parameters).
- `learning_rate`: defaults to 0.001. Larger values train faster but can diverge, and the largest safe value is smaller for ratings on a larger scale.
- `n_iterations` and `tol`: the maximum number of passes (1000) and the convergence threshold (1e-6).
- `use_bias`: set to False for a plain non-negative factorization without the bias terms.
- `temporal_reg` and `dilate_by_nsamples`: for time-series data, see below.
- `clip_predictions` and `clip_range`: predictions are clipped to the range of the observed ratings by default, or to an explicit `(min, max)`.

`random_state` controls both the starting values of the factors and the order ratings are visited in, so a fit is reproducible given the same seed.

### Without bias terms

```python
model = NNMF_sgd(data, n_mask_items=0.5, random_state=0)
model.fit(n_factors=5, use_bias=False)

model.global_bias            # 0.0
np.allclose(model.predictions, model.user_vecs @ model.item_vecs)   # True (before clipping)
```

### Time-series data

There are two ways to use the similarity between neighbouring time-points, and they can be compared on held-out error like any other setting.

```python
# Simulated continuous ratings: 30 users x 200 time-points that drift smoothly
courses = np.cumsum(rng.normal(size=(200, 3)), axis=0)
ts = 50 + rng.normal(size=(30, 3)) @ courses.T
ts = pd.DataFrame(np.clip(ts + rng.normal(scale=5, size=ts.shape), 0, 100))

model = NNMF_sgd(ts, n_mask_items=0.5, random_state=0)

# 1) Dilation: copy each observed rating onto its neighbouring time-points before training
model.fit(dilate_by_nsamples=5)

# 2) Temporal penalty: leave the data alone and penalize predictions that change quickly
model.fit(temporal_reg=1000)
```

Notes on the temporal penalty:

- Time-points are assumed to be equally spaced and in column order.
- **The amount of smoothing is not learned.** `temporal_reg` plays the role that the kernel width plays in dilation and has to be chosen. This is the main difference from `BPMF(temporal_order=...)`, which learns it.
- Useful values depend on the scale of the ratings and on the learning rate. With the default learning rate, values around 1000 work well for ratings on a 0-100 scale. Results are not very sensitive within a factor of about three either way.
- Like `BPMF`, time series usually need many factors. Keep the default `n_factors` unless held-out error says otherwise.
- It creates no extra training data, so the training error and the range used for clipping still describe the ratings that were actually observed.

### Choosing hyper-parameters

`tune_hyperparameters` compares candidate `.fit()` arguments by how well each predicts held-out ratings, and returns the best combination. Every combination of the values in the grid is tried.

```python
from neighbors import tune_hyperparameters

out = tune_hyperparameters(
    NNMF_sgd,
    ts,
    {"temporal_reg": [0, 100, 300, 1000, 3000]},
    n_mask_items=0.5,
    random_state=0,
)
out["best_params"]           # e.g. {'temporal_reg': 1000}
out["results"]               # one row per combination, best first

model = NNMF_sgd(ts, n_mask_items=0.5, random_state=0)
model.fit(**out["best_params"])
```

Data are split the same way as in `estimate_performance`: dense data are randomly masked several times, and data that are already sparse have their observed ratings split into folds. Any `.fit()` argument can go in the grid, including the regularization strengths, `n_factors` and `dilate_by_nsamples`, and arguments to hold fixed go in `fit_kwargs`.

Two things to keep in mind when reporting the result:

- The winning combination's score is slightly optimistic, because the same held-out ratings were used to choose it. Pass `nested=True` for an estimate that does not have this problem; it repeats the search inside each training split and costs several times as many fits. With a handful of candidates the difference is usually small.
- On sparse data, each fold is trained on fewer ratings than the final model will be, so cross-validated error is somewhat *higher* than the error of a fit to all the data. More folds (`n_folds=10`) reduce this.

## How the time-series options compare

On the continuous story ratings from [Jolly et al. (2022)](#references) (8 stories, 28-46 raters, 312-1059 time-points each, ratings from 0 to 100), with the best setting for each method and error averaged over stories and 10 random maskings:

| Ratings held out | `NNMF_sgd` alone | `NNMF_sgd` + dilation | `NNMF_sgd` + temporal penalty | `BPMF` + temporal prior |
|---|---|---|---|---|
| 10% | 10.50 | 3.04 | 3.24 | 2.80 |
| 50% | 13.69 | 4.62 | 4.37 | 3.89 |
| 90% | 20.57 | 8.72 | 8.42 | 7.34 |

Values are root mean squared error on the held-out ratings, computed per rater and averaged. Either option is far better than ignoring time. Dilation is slightly ahead when most ratings are observed and the temporal penalty when most are missing. `BPMF` with its temporal prior is the most accurate throughout and also gives uncertainty estimates, but a fit takes about a minute against about a tenth of a second for `NNMF_sgd`.

## References

- Funk, S. (2006). [Netflix update: Try this at home](https://sifter.org/~simon/journal/20061211.html).
- Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer*, 42(8), 30–37.
- Yu, H.-F., Rao, N., & Dhillon, I. S. (2016). Temporal regularized matrix factorization for high-dimensional time series prediction. *Advances in Neural Information Processing Systems*, 29.
- Jolly, E., Farrens, M., Greenstein, N., Eisenbarth, H., Reddan, M. C., Andrews, E., ... & Chang, L. J. (2022). Recovering individual emotional states from sparse ratings using collaborative filtering. *Affective Science*, 3(4), 799–817.
