"""
Core algorithms for collaborative filtering
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from numba.core.errors import NumbaPerformanceWarning
from scipy.stats import norm

from ._fit import bpmf_gibbs, bptf_gibbs, mult, run_chains, sgd
from .base import Base, BaseNMF
from .utils import nanpdist

__all__ = ["Mean", "KNN", "NNMF_mult", "NNMF_sgd", "BPMF", "BPTF"]


class Mean(Base):
    """
    The Mean algorithm simply uses the mean of other users to make predictions about items. It's primarily useful as a good baseline model.
    """

    def __init__(
        self, data, mask=None, n_mask_items=None, verbose=True, random_state=None
    ):
        """
        Args:
            data (pd.DataFrame): users x items dataframe
            mask (pd.DataFrame, optional): A boolean dataframe used to split the data into 'observed' and 'missing' datasets. Defaults to None.
            n_mask_items (int/float, optional): number of items to mask out, while the rest are treated as observed; Defaults to None.
            data_range (int/float, optional): max - min of the data; Default computed from the input data. This is useful to set manually in case the input data do not span the full range of possible values
            random_state (None, int, RandomState): a seed or random state used for all internal random operations (e.g. randomly mask half the data given n_mask_item = .05). Passing None will generate a new random seed. Default None.
            verbose (bool; optional): print any initialization warnings; Default True

        """
        super().__init__(
            data, mask, n_mask_items, random_state=random_state, verbose=verbose
        )
        self.mean = None

    def fit(self, dilate_by_nsamples=None, axis=0, **kwargs):
        """Fit model to train data. Simply learns item-wise mean using observed (non-missing) values.

        Args:
            dilate_ts_n_samples (int): will dilate masked samples by n_samples to leverage auto-correlation in estimating time-series data
            axis (int): dimension along which to compute mean, 0 = mean across users separately by item, 1 = mean across items separately by user; Default 0

        """

        # Call parent fit which acts as a guard for non-masked data
        super().fit()
        self._warn_unused_fit_kwargs(kwargs)

        self.dilate_mask(n_samples=dilate_by_nsamples)
        self.mean = self.masked_data.mean(skipna=True, axis=axis)
        self._predict()
        self.is_fit = True

    def _predict(self):
        """Predict missing items using other subject's item means."""

        # Always predict mean (learned on observed values) for observed and missing values
        self.predictions = pd.concat([self.mean] * self.data.shape[0], axis=1).T
        self.predictions.index = self.data.index
        self.predictions.columns = self.data.columns


class KNN(Base):
    """
    The K-Nearest Neighbors algorithm makes predictions using a weighted mean of a subset of similar users. Similarity can be controlled via the `metric` argument to the `.fit` method, and the number of other users can be controlled with the `k` argument to the `.predict` method. NOTE: If user similiarity cannot be computed or no observed ratings have been made by the top k simililar users, this algorithm will fallback to the global mean on observed data for prediction (i.e. like the `Mean` model).
    """

    def __init__(
        self, data, mask=None, n_mask_items=None, verbose=True, random_state=None
    ):
        """
        Args:
            data (pd.DataFrame): users x items dataframe
            mask (pd.DataFrame, optional): A boolean dataframe used to split the data into 'observed' and 'missing' datasets. Defaults to None.
            n_mask_items (int/float, optional): number of items to mask out, while the rest are treated as observed; Defaults to None.
            data_range (int/float, optional): max - min of the data; Default computed from the input data. This is useful to set manually in case the input data do not span the full range of possible values
            random_state (None, int, RandomState): a seed or random state used for all internal random operations (e.g. randomly mask half the data given n_mask_item = .05). Passing None will generate a new random seed. Default None.
            verbose (bool; optional): print any initialization warnings; Default True

        """
        super().__init__(
            data, mask, n_mask_items, random_state=random_state, verbose=verbose
        )
        self.user_similarity = None
        self.metric = None

    def __repr__(self):
        return f"{super().__repr__()[:-1]}, similarity_metric={self.metric})"

    def fit(
        self,
        k=10,
        metric="correlation",
        axis=0,
        dilate_by_nsamples=None,
        skip_refit=False,
        **kwargs,
    ):
        """Fit collaborative model to train data.  Calculate similarity between subjects across items. Repeated called to fit with different k, but the same previous arguments will re-use the computed user x user similarity matrix.

        Args:
            k (int): maximum number of other users to use when making a prediction for a single user. If set to None will use all users. Default 10. Note: it's possible for predictions to come from fewer than k other users if a particular user has fewer similar neighbors with positive similarity scores.
            metric (str; optional): type of similarity. One of 'correlation', 'spearman', 'kendall', 'cosine', or 'pearson'. 'pearson' is just an alias for 'correlation'. Default 'correlation'.
            axis (int): dimension along which to compute mean, 0 = mean across users separately by item, 1 = mean across items separately by user; Default 0
            skip_refit (bool; optional): skip re-estimation of user x user similarity matrix. Faster if only exploring different k and no other model parameters or masks are changing. Default False.
        """

        metrics = ["pearson", "spearman", "kendall", "cosine", "correlation"]
        if metric not in metrics:
            raise ValueError(f"metric must be one of {metrics}")

        self.metric = metric

        if metric == "correlation":
            metric = "pearson"

        # Call parent fit which acts as a guard for non-masked data
        super().fit()
        self._warn_unused_fit_kwargs(kwargs)

        # If fit is being called more than once in a row with different k, but no other arguments are changing, reuse the last computed similarity matrix to save time. Otherwise re-calculate it
        if not skip_refit:
            self.dilate_mask(n_samples=dilate_by_nsamples)

            # Store the mean because we'll use it in cases we can't make a prediction
            self.mean = self.masked_data.mean(skipna=True, axis=axis)

            if metric in ["pearson", "kendall", "spearman"]:
                # Fall back to pandas
                sim = self.masked_data.T.corr(method=metric)
            else:
                # Convert distance metrics to similarity (currently only cosine)
                sim = pd.DataFrame(
                    1 - nanpdist(self.masked_data.to_numpy(), metric=metric),
                    index=self.masked_data.index,
                    columns=self.masked_data.index,
                )

            self.user_similarity = sim
        self._predict(k=k)
        self.is_fit = True

    def _predict(self, k):
        """Make predictions using computed user similarities.

        Args:
            k (int): number of closest neighbors to use

        """

        # Cast to float because an item that every user rated has no NaNs, so with integer ratings its column stays integer and cannot hold predictions
        predictions = self.masked_data.astype(float)

        for row_idx, _ in self.masked_data.iterrows():
            user_prediction_error = False
            # Get the similarity of this user to all other users, ignoring self-similarity
            top_user_sims = self.user_similarity.loc[row_idx].drop(row_idx)
            if top_user_sims.isnull().all():
                warnings.warn(
                    f"User {row_idx} has no variance in their ratings. Impossible to compute similarity with other users. Falling back to global mean for all predictions",
                    stacklevel=2,
                )
                user_prediction_error = True  # can't predict
            else:
                # Remove nan users and sort
                top_user_sims = top_user_sims[~top_user_sims.isnull()].sort_values(
                    ascending=False
                )
                if len(top_user_sims) == 0:
                    user_prediction_error = True  # can't predict
                else:
                    # Get top k if requested
                    if k is not None:
                        top_user_sims = top_user_sims[: k + 1]

                    # Rescale similarity scores to the range 0 - 1, which has the effect of zeroing out negative similarities for currently supported similarity metrics.
                    # NOTE: we should revisit this approach for non-normalized similarity metrics e.g. euclidean distance
                    top_user_sims = top_user_sims.clip(lower=0, upper=1)

                    # No top users with positive correlations
                    if len(np.nonzero(top_user_sims.to_numpy())[0]) == 0:
                        user_prediction_error = True
                    else:
                        # NOTE: this code block is just a vectorized version of looping over every item for the current user and seeing whether we have observed ratings for each of the k other users to make a prediction with. We do this because for each item the *actual* number of other users' data availble for prediction will vary between 0-k based the pattern of sparsity

                        # Get the observed ratings from top users
                        top_user_ratings = self.masked_data.loc[top_user_sims.index, :]

                        # Make predictions = user_similarity_scores (column vector) * user x item (matrix of observed ratings)
                        # Do this in pandas rather than numpy because numpy will return nans when summing items if any item is nan
                        # Yields user x item matrix of ratings scaled by similarities
                        preds = (top_user_sims * top_user_ratings.T).T
                        # Add up the ratings from other users ignoring NaNs; this serves as the numerator of the formula
                        rating_sums = preds.sum()

                        # Now some of the values in preds will be nan because we never observed a rating for that user + item combo. We need to know how many are nans and which exact ones, because we need to sum down users for preds and then divide by the sum of the similarity weights we did end up using.
                        # Get locations of where we were able to make a prediction.
                        preds_mask = ~preds.isnull()
                        # Broadcast the user similarity vector over the user x item matrix so each column now contains the user similarity score if observed a prediction from that user and a 0 if not (True is converted to 1 during this multiplication whereas False is converted to 0)
                        user_sims_mat = (preds_mask.T * top_user_sims).T
                        # Now we can just sum down the rows which will give us the sum of the similarity weights we actually used
                        sim_sums = user_sims_mat.sum()
                        # Finally get the predictions by dividing the sum of ratings by sum of similarities we ended up using. This is how Surprise does it too: https://github.com/NicolasHug/Surprise/blob/master/surprise/prediction_algorithms/knns.py#L124
                        preds = rating_sums / sim_sums

                        # For items we can't predict because we never observed any ratings from the top k users for that item, fill in with the global mean for that item
                        if preds.isnull().any():
                            preds[preds.isnull()] = self.mean[preds.isnull()]

                        predictions.loc[row_idx] = preds.to_numpy()

            # Handle cases where we were unable to make any predictions for this user
            if user_prediction_error:
                warnings.warn(
                    f"Not enough similar users with data to make any predictions for user {row_idx}. Falling back to global mean for all predictions",
                    stacklevel=2,
                )
                predictions.loc[row_idx, :] = self.mean.to_numpy()

        self.predictions = predictions

    def plot_user_similarity(
        self, figsize=(8, 8), label_fontsize=16, hide_title=False, heatmap_kwargs=None
    ):
        """
        Plot a heatmap of user x user similarities learned on the observed data

        Args:
            figsize (tuple, optional): matplotlib figure size. Defaults to (8, 8).
            label_fontsize (int; optional): fontsize for title text; Default 16
            hide_title (bool; optional): hide title containing metric information; Default False
            heatmap_kwargs (dict, optional): addition arguments to seaborn.heatmap.

        Returns:
            ax: matplotib axis handle
        """
        if not self.is_fit:
            raise ValueError("Model as not been fit")
        if self.metric in ["correlation", "pearson", "spearman"]:
            vmin, vmax = -1, 1
            cmap = "RdBu_r"
        else:
            vmin, vmax = 0, 1
            cmap = None

        _, ax = plt.subplots(1, 1, figsize=figsize)
        _ = ax.set(xlabel=None, ylabel=None)

        ax = sns.heatmap(
            self.user_similarity,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            square=True,
            ax=ax,
            **(heatmap_kwargs or {}),
        )
        if not hide_title:
            _ = ax.set_title(f"Metric: {self.metric}", fontsize=label_fontsize)
        return ax


class NNMF_mult(BaseNMF):
    """
    The non-negative matrix factorization algorithm tries to decompose a users x items matrix into two additional matrices: users x factors and factors x items.

    Training is performed via multiplicative updating and continues until convergence or the maximum number of training iterations has been reached. Unlike the `NNMF_sgd`, this implementation takes no hyper-parameters and thus is simpler and faster to use, but less flexible, i.e. no regularization.

    The number of factors, convergence, and maximum iterations can be controlled with the `n_factors`, `tol`, and `max_iterations` arguments to the `.fit` method. By default the number of factors = the number items.

    The implementation here follows closely that of Lee & Seung, 2001 (eq 4): https://papers.nips.cc/paper/2000/file/f9d1152547c0bde01830b7e8bd60024c-Paper.pdf, with missing entries masked out of the update following Zhu, 2016: https://arxiv.org/pdf/1612.06037.pdf

    *Note*: `random_state` does not control the sgd fit, only the initialization of the factor matrices
    """

    def __init__(
        self, data, mask=None, n_mask_items=None, verbose=True, random_state=None
    ):
        """
        Args:
            data (pd.DataFrame): users x items dataframe
            mask (pd.DataFrame, optional): A boolean dataframe used to split the data into 'observed' and 'missing' datasets. Defaults to None.
            n_mask_items (int/float, optional): number of items to mask out, while the rest are treated as observed; Defaults to None.
            data_range (int/float, optional): max - min of the data; Default computed from the input data. This is useful to set manually in case the input data do not span the full range of possible values
            random_state (None, int, RandomState): a seed or random state used for all internal random operations (e.g. randomly mask half the data given n_mask_item = .05). Passing None will generate a new random seed. Default None.
            verbose (bool; optional): print any initialization warnings; Default True

        """
        super().__init__(
            data, mask, n_mask_items, random_state=random_state, verbose=verbose
        )
        self.H = None  # factors x items
        self.W = None  # user x factors
        self.n_factors = None

    def __repr__(self):
        return f"{super().__repr__()[:-1]}, n_factors={self.n_factors})"

    def fit(
        self,
        n_factors=None,
        n_iterations=1000,
        tol=1e-6,
        eps=1e-6,
        verbose=False,
        dilate_by_nsamples=None,
        clip_predictions=True,
        clip_range=None,
        **kwargs,
    ):
        """Fit NNMF collaborative filtering model to train data using multiplicative updating.

        Given non-negative matrix `V` find non-negative factors `W` and `H` by minimizing `||V - WH||^2`.

        Args:
            n_factors (int, optional): number of factors to learn. Defaults to None which includes all factors.
            n_iterations (int, optional): total number of training iterations if convergence is not achieved. Defaults to 5000.
            tol (float, optional): Convergence criteria. Model is considered converged if the change in error during training < tol. Defaults to 0.001.
            eps (float; optiona): small value added to denominator of update rules to avoid divide-by-zero errors; Default 1e-6.
            verbose (bool, optional): print information about training. Defaults to False.
            dilate_by_nsamples (int, optional): How many items to dilate by prior to training. Defaults to None.
            clip_predictions (bool, optional): clip predictions to the rating range, since factorization alone can produce predictions outside it. This is the same approach the [Surprise](https://surpriselib.com/) package takes when making predictions. Defaults to True.
            clip_range (tuple, optional): explicit (min, max) bounds to clip to, e.g. the full rating scale. Defaults to None which uses the min and max of the observed (training) ratings.
        """

        # Call parent fit which acts as a guard for non-masked data
        super().fit()
        self._warn_unused_fit_kwargs(kwargs)

        n_users, n_items = self.data.shape
        self._check_n_factors(n_factors, n_users, n_items)

        if not isinstance(n_iterations, (int, np.integer)) or n_iterations < 1:
            raise ValueError("n_iterations must be an integer of at least 1")
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError(
                "eps must be a positive number; it keeps the updates from dividing by zero"
            )

        if n_factors is None:
            n_factors = min([n_users, n_items])

        self.n_factors = n_factors
        self._set_clipping(clip_predictions, clip_range)

        # Initialize W and H as non-negative scaled random values
        # We use random initialization scaled by the number of factors not unlike sklearn: https://github.com/scikit-learn/scikit-learn/blob/95119c13af77c76e150b753485c662b7c52a41a2/sklearn/decomposition/_nmf.py#L334
        self.W = np.abs(
            self.random_state.normal(scale=1.0 / n_factors, size=(n_users, n_factors))
        )
        self.H = np.abs(
            self.random_state.normal(scale=1.0 / n_factors, size=(n_factors, n_items))
        )

        # Whereas in SGD we explicitly pass in indices of training data for fitting, here we exclude missing (test) entries from the multiplicative update by masking. The numerators use X with missing entries set to 0 and the denominators use M * (W @ H), so missing entries contribute nothing to either. See Zhu, 2016 for more details: https://arxiv.org/pdf/1612.06037.pdf
        self.dilate_mask(n_samples=dilate_by_nsamples)

        # Binary mask of training entries (respects dilation) and fillna(0) which is equivalent to hadamard (element-wise) product with that mask
        M = (~self.masked_data.isnull()).to_numpy().astype(np.float64)
        X = self.masked_data.fillna(0).to_numpy(dtype=np.float64)
        if not M.any():
            raise ValueError("There are no observed ratings to fit the model to")
        # Each update multiplies a factor by a ratio whose numerator is a sum of ratings times factors. A negative rating can make that ratio negative, and with it the factors
        if X.min() < 0:
            raise ValueError(
                "NNMF_mult requires non-negative ratings, because multiplicative updates only keep the factors non-negative when the data are. Shift the ratings to be >= 0 or use NNMF_sgd"
            )

        # Run multiplicative updating
        # Silence numba warning until this issue gets fixed: https://github.com/numba/numba/issues/4585
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)
            error_history, converged, n_iter, delta, norm_rmse, W, H = mult(
                X,
                M,
                self.W,
                self.H,
                self._training_range(),
                eps,
                tol,
                n_iterations,
                verbose,
            )

        # A user or item with no training ratings has a numerator of zero in its update, which sets its factors to exactly zero and its predictions to zero. Give it the average of the trained factors instead, which predicts what the average user (or item) would
        for factors, rated in [(W, M.any(axis=1)), (H.T, M.any(axis=0))]:
            if not rated.all() and rated.any():
                factors[~rated] = factors[rated].mean(axis=0)

        # Save outputs to model
        self.W, self.H = W, H
        self.error_history = error_history
        self._n_iter = n_iter
        self._delta = delta
        self._norm_rmse = norm_rmse
        self.converged = converged

        if verbose:
            if self.converged:
                print("\n\tCONVERGED!")
                print(f"\n\tFinal Iteration: {self._n_iter}")
                print(f"\tFinal Delta: {np.round(self._delta)}")
            else:
                print("\tFAILED TO CONVERGE (n_iter reached)")
                print(f"\n\tFinal Iteration: {self._n_iter}")
                print(f"\tFinal delta exceeds tol: {tol} <= {self._delta}")

            print(f"\tFinal Norm Error: {np.round(100 * norm_rmse, 2)}%")
        self._predict()
        self.is_fit = True

    def _predict(self):
        """Predict subjects' missing items using NNMF with multiplicative updating"""

        predictions = self.W @ self.H
        if self.clip_predictions:
            predictions = self._clip_predictions(predictions)
        self.predictions = pd.DataFrame(
            predictions, index=self.data.index, columns=self.data.columns
        )


class NNMF_sgd(BaseNMF):
    """
    The non-negative matrix factorization algorithm tries to decompose a users x items matrix into two additional matrices: users x factors and factors x items.

    Training is performed via stochastic-gradient-descent and continues until convergence or the maximum number of iterations has been reached. Unlike `NNMF_mult` errors during training are used to update latent factors *separately* for each user/item combination. Additionally this implementation is more flexible as it supports hyperparameters for various kinds of regularization at the cost of increased computation time.

    The number of factors, convergence, and maximum iterations can be controlled with the `n_factors`, `tol`, and `n_iterations` arguments to the `.fit` method. By default the number of factors = the smaller of the number of users and items.

    Predictions are the product of the non-negative user and item factors *plus* three bias terms: the mean rating, an offset for each user, and an offset for each item. The bias terms are not constrained to be non-negative. Use `.fit(use_bias=False)` to drop them and fit a plain non-negative factorization, in which predictions come from the factors alone.

    For time-series data, where the items are consecutive time-points, there are two ways to make use of the similarity between neighbouring time-points. `.fit(dilate_by_nsamples=...)` copies each observed rating onto its neighbouring time-points before training. `.fit(temporal_reg=...)` instead leaves the training data alone and penalizes the model for predictions that change quickly from one time-point to the next.

    `random_state` controls both the initialization of the factor matrices and the order in which ratings are visited during training, so fits are reproducible given the same `random_state`

    Training for too long fits noise in the observed ratings, especially with many factors and no regularization. `.fit(validation_fraction=...)` guards against this by setting aside some of the observed ratings and using them to decide how long to train.

    Users and items with no observed ratings cannot be learned about. They are given the average of the other users' (or items') factors, so their predictions are those of an average user (or item).

    **Important Note**: model fitting can be highly sensitive to the regularization hyper-parameters passed to `.fit`. These hyper-parameters control the amount of regularization used when learning user and item factors and biases. By default *no regularization* is performed. For some combinations of hyper-parameters (e.g. large `user_fact_reg` and small `item_fact_reg`) latent vectors can blow up to infinity producing `NaNs` in model estimates. Model fitting will not fail in these cases so **caution** should be taken when making use of hyper-parameters.

    """

    def __init__(
        self, data, mask=None, n_mask_items=None, verbose=True, random_state=None
    ):
        """
        Args:
            data (pd.DataFrame): users x items dataframe
            mask (pd.DataFrame, optional): A boolean dataframe used to split the data into 'observed' and 'missing' datasets. Defaults to None.
            n_mask_items (int/float, optional): number of items to mask out, while the rest are treated as observed; Defaults to None.
            data_range (int/float, optional): max - min of the data; Default computed from the input data. This is useful to set manually in case the input data do not span the full range of possible values
            random_state (None, int, RandomState): a seed or random state used for all internal random operations (e.g. randomly mask half the data given n_mask_item = .05). Passing None will generate a new random seed. Default None.
            verbose (bool; optional): print any initialization warnings; Default True

        """
        super().__init__(
            data, mask, n_mask_items, random_state=random_state, verbose=verbose
        )
        self.n_factors = None

    def __repr__(self):
        return f"{super().__repr__()[:-1]}, n_factors={self.n_factors})"

    # With early stopping, how far above its lowest value validation error has to be before it counts as worse
    _validation_tol = 0.02

    def fit(
        self,
        n_factors=None,
        item_fact_reg=0.0,
        user_fact_reg=0.0,
        item_bias_reg=0.0,
        user_bias_reg=0.0,
        learning_rate=0.001,
        n_iterations=1000,
        tol=1e-6,
        verbose=False,
        dilate_by_nsamples=None,
        clip_predictions=True,
        clip_range=None,
        use_bias=True,
        temporal_reg=0.0,
        temporal_order=1,
        validation_fraction=None,
        patience=5,
        **kwargs,
    ):
        """
        Fit NNMF collaborative filtering model using stochastic-gradient-descent. **Note:** Some combinations of fit parameters may lead to degenerate fits due to use and item vectors converging to infinity. Because no constraints are imposed on the values these parameters can take, please adjust them with caution. If you encounter NaNs in your predictions it's likely because of the specific combination of parameters you chose and you can try refitting with the default settings (i.e. no regularization and learning rate = 0.001). Use `verbose=True` to help determine at what iteration these degenerate fits occur.

        Args:
            n_factors (int, optional): number of factors to learn. Defaults to None which includes all factors.
            item_fact_reg (float, optional): item factor regularization to apply. Defaults to 0.0.
            user_fact_reg (float, optional): user factor regularization to apply. Defaults to 0.0.
            item_bias_reg (float, optional): item bias regularization to apply. Ignored when `use_bias=False`. Defaults to 0.0.
            user_bias_reg (float, optional): user bias regularization to apply. Ignored when `use_bias=False`. Defaults to 0.0.
            learning_rate (float, optional): how quickly to integrate errors during training. Defaults to 0.001.
            n_iterations (int, optional): total number of training iterations if convergence is not achieved. Defaults to 1000.
            tol (float, optional): Convergence criteria. Model is considered converged once the training error has changed by less than tol from one iteration to the next on `patience` iterations in a row. Defaults to 1e-6.
            verbose (bool, optional): print information about training. Defaults to False.
            dilate_by_nsamples (int, optional): How many items to dilate by prior to training. Defaults to None.
            clip_predictions (bool, optional): clip predictions to the rating range, since the unconstrained bias terms can otherwise push predictions outside it (e.g. negative values despite all-positive ratings). This is the same approach the [Surprise](https://surpriselib.com/) package takes when making predictions. Defaults to True.
            clip_range (tuple, optional): explicit (min, max) bounds to clip to, e.g. the full rating scale. Defaults to None which uses the min and max of the observed (training) ratings.
            use_bias (bool, optional): include the mean rating and per-user and per-item offsets in the model. With False, `.global_bias`, `.user_bias` and `.item_bias` are all zero and predictions are just the product of the non-negative factors `user_vecs @ item_vecs`, i.e. a plain non-negative matrix factorization like `NNMF_mult` but trained with SGD and with the option of regularization. The factors then have to account for the overall level of the ratings themselves. Defaults to True.
            temporal_reg (float, optional): for time-series data whose items are equally spaced time-points. Penalizes changes in the item factors (and item biases) from one time-point to the next, so neighbouring time-points get similar predictions; larger values give smoother predictions. This is an alternative to `dilate_by_nsamples` that does not create extra training data, and it also fills in time-points that no user rated by interpolating between their neighbours. Unlike `BPMF(temporal_order=...)`, which learns how much to smooth, the amount here is fixed by this value and has to be chosen, e.g. by comparing held-out error across a few values spanning several orders of magnitude. Useful values depend on the rating scale, the learning rate and how sparse the ratings are: with the default learning rate and ratings on a 0-100 scale, values from around 1000 (half of time-points rated) to several hundred thousand (a few percent rated) have worked best. Defaults to 0.0 which treats items as exchangeable.
            temporal_order (int, optional): what `temporal_reg` penalizes. 1 penalizes changes between neighbouring time-points, which pulls trajectories toward being flat. 2 penalizes changes in the *rate* of change, which pulls them toward straight lines and so leaves steady trends alone. The same `temporal_reg` smooths much less with 2 than with 1, so it needs a larger value. Defaults to 1.
            validation_fraction (float, optional): turns on early stopping. This fraction of the observed ratings is set aside, the model is trained on the rest, and the error on the set-aside ratings is tracked after every iteration to find how long to train for before the model starts fitting noise. The model is then trained again on *all* of the observed ratings for that many iterations. The tracked error is saved in `.validation_history` and the number of iterations chosen in `.best_iteration`. Training is only cut short when the set-aside error gets clearly worse (more than 2% above its lowest value for `patience` iterations in a row), so a fit that keeps improving slowly runs for all `n_iterations`. Costs up to twice as long as a plain fit. Defaults to None which trains until the training error converges or `n_iterations` is reached.
            patience (int, optional): how many iterations in a row a stopping criterion has to be met before training stops. Applies to `tol` and to early stopping. Defaults to 5.
        """

        # Call parent fit which acts as a guard for non-masked data
        super().fit()

        self._warn_unused_fit_kwargs(kwargs)

        # initialize variables
        n_users, n_items = self.data.shape
        self._check_n_factors(n_factors, n_users, n_items)
        if not isinstance(n_iterations, (int, np.integer)) or n_iterations < 1:
            raise ValueError("n_iterations must be an integer of at least 1")
        if not np.isfinite(temporal_reg) or temporal_reg < 0:
            raise ValueError("temporal_reg must be a non-negative number")
        if temporal_order not in (1, 2):
            raise ValueError("temporal_order must be 1 or 2")
        if not isinstance(patience, (int, np.integer)) or patience < 1:
            raise ValueError("patience must be an integer of at least 1")
        if validation_fraction is not None and not 0 < validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1")

        if n_factors is None:
            n_factors = min([n_users, n_items])

        self.n_factors = n_factors
        self._set_clipping(clip_predictions, clip_range)
        self.item_fact_reg = item_fact_reg
        self.user_fact_reg = user_fact_reg
        self.item_bias_reg = item_bias_reg
        self.user_bias_reg = user_bias_reg
        self.use_bias = use_bias
        self.temporal_reg = temporal_reg
        self.temporal_order = temporal_order
        self.error_history = []

        # Perform dilation if requested
        self.dilate_mask(n_samples=dilate_by_nsamples)

        def training_cells(frame):
            """Row indices, column indices and values of the non-missing cells; np.nonzero returns row and column indices that when iterated over simultaneosly yield the [row_index, col_index] of each training observation, and the values are aligned with them"""
            values = frame.to_numpy(dtype=np.float64)
            rows, cols = np.nonzero(~np.isnan(values))
            return rows, cols, values[rows, cols]

        # The training cells are read off masked_data itself (which respects dilation) rather than the mask. masked_data is built by aligning the mask to the data by label, so its non-missing cells are the training set even if the mask's rows or columns are in a different order to the data's
        row_indices, col_indices, ratings = training_cells(self.masked_data)
        if len(ratings) == 0:
            raise ValueError("There are no observed ratings to fit the model to")

        # Random starting values for the factors, oriented user x factor and item x factor. The kernel works on one contiguous row of factors per user and per item
        init_user_vecs = np.abs(
            self.random_state.normal(scale=1.0 / n_factors, size=(n_users, n_factors))
        )
        init_item_vecs = np.ascontiguousarray(
            np.abs(
                self.random_state.normal(
                    scale=1.0 / n_factors, size=(n_factors, n_items)
                )
            ).T
        )

        # Generate seed for shuffling within sgd
        seed = self.random_state.randint(np.iinfo(np.int32).max)
        data_range = self._training_range()
        no_ratings = np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), np.empty(0)

        def run(rows, cols, values, n_iterations, tol, validation=no_ratings):
            """Train from the starting values on the given ratings"""
            # Global, user, and item biases. Without biases these all stay at zero
            # The global bias is the mean of the training ratings, so every rating counts equally however many ratings its item has
            global_bias = values.mean() if use_bias else 0.0
            out = sgd(
                values,
                rows,
                cols,
                seed,
                global_bias,
                data_range,
                float(tol),
                np.zeros(n_users),
                init_user_vecs.copy(),
                float(user_bias_reg),
                float(user_fact_reg),
                np.zeros(n_items),
                init_item_vecs.copy(),
                float(item_bias_reg),
                float(item_fact_reg),
                n_iterations,
                float(learning_rate),
                use_bias,
                float(temporal_reg),
                temporal_order,
                patience,
                self._validation_tol,
                validation[2],
                validation[0],
                validation[1],
                verbose,
            )
            return (global_bias, *out)

        self.validation_history = None
        self.best_iteration = None
        stopped_early = False
        if validation_fraction is not None:
            # Early stopping. Hold out some of the observed ratings, train on the rest while tracking error on the held-out ones, and note the pass at which that error was lowest
            # The split is made on the raw observed ratings, before any dilation, so that no copy of a held-out rating is left among the training ratings
            observed = self.data[self.mask]
            obs_rows, obs_cols, obs_ratings = training_cells(observed)
            n_val = int(round(validation_fraction * len(obs_ratings)))
            if n_val < 1 or n_val >= len(obs_ratings):
                raise ValueError(
                    "validation_fraction leaves no ratings to validate on or none to train on"
                )
            held_out = self.random_state.permutation(len(obs_ratings))[:n_val]
            kept = observed.to_numpy(dtype=np.float64, copy=True)
            kept[obs_rows[held_out], obs_cols[held_out]] = np.nan
            kept = pd.DataFrame(kept, index=observed.index, columns=observed.columns)
            if dilate_by_nsamples is not None:
                kept = kept.apply(
                    lambda x: self._conv_ts_mean_overlap(
                        x, n_samples=dilate_by_nsamples
                    ),
                    axis=1,
                    result_type="broadcast",
                )
            first = run(
                *training_cells(kept),
                n_iterations,
                tol,
                validation=(
                    obs_rows[held_out],
                    obs_cols[held_out],
                    obs_ratings[held_out],
                ),
            )
            self.validation_history = first[2]
            # Only refit if the first stage did not diverge; if it did, the refit below runs as usual and reports it
            if not first[4]:
                # The latest pass whose validation error was within the tolerance of the lowest. Later rather than lowest because the error after each pass jitters, so among passes that validation cannot tell apart the lowest is partly luck, and the refit has more ratings to train on than this stage did
                near_best = self.validation_history <= self.validation_history.min() * (
                    1 + self._validation_tol
                )
                self.best_iteration = int(np.flatnonzero(near_best)[-1]) + 1
                stopped_early = bool(first[3])
                # Then train on *all* of the observed ratings for that many passes, so the held-out ratings are not wasted
                n_iterations, tol = self.best_iteration, -1.0

        (
            self.global_bias,
            error_history,
            _,
            converged,
            error_is_nan,
            n_iter,
            delta,
            norm_rmse,
            user_bias,
            user_vecs,
            item_bias,
            item_vecs,
        ) = run(row_indices, col_indices, ratings, n_iterations, tol)
        converged = bool(converged or stopped_early)

        # The kernel checks each error before updating, so an update that overflows on the last ratings it visits is never seen by that check. Catch it here so a diverged fit is always flagged
        if not error_is_nan and not all(
            np.isfinite(arr).all()
            for arr in (user_bias, user_vecs, item_bias, item_vecs)
        ):
            error_is_nan, converged = True, False

        # Users and items with no training ratings are never updated, so they would be left with their random starting values. Give them the average of the trained factors instead, which predicts what the average user (or item) would
        # With a temporal penalty, items without ratings have already been filled in from their neighbours
        if not error_is_nan:
            for vecs, indices, n in [
                (user_vecs, row_indices, n_users),
                (item_vecs, col_indices, n_items),
            ]:
                unrated = np.bincount(indices, minlength=n) == 0
                if vecs is item_vecs and temporal_reg > 0:
                    continue
                if unrated.any() and not unrated.all():
                    vecs[unrated] = vecs[~unrated].mean(axis=0)

        # Save outputs to model, orienting item factors back to factor x item
        (
            self.error_history,
            self.user_bias,
            self.user_vecs,
            self.item_bias,
            self.item_vecs,
        ) = (
            error_history,
            user_bias,
            user_vecs,
            item_bias,
            np.ascontiguousarray(item_vecs.T),
        )

        self._n_iter = n_iter
        self._delta = delta
        self._norm_rmse = norm_rmse
        self.converged = converged
        self.error_is_nan = bool(error_is_nan)
        if verbose:
            if self.converged:
                print("\n\tCONVERGED!")
                print(f"\n\tFinal Iteration: {self._n_iter}")
                print(f"\tFinal Delta: {self._delta:.3g}")
            elif self.error_is_nan:
                print("\tFAILED TO CONVERGE (predictions are NaN)")
                print(f"\n\tFinal Iteration: {self._n_iter}")
            else:
                print("\tFAILED TO CONVERGE (n_iter reached)")
                print(f"\n\tFinal Iteration: {self._n_iter}")
                print(f"\tFinal delta exceeds tol: {tol} <= {self._delta}")

            print(f"\tFinal Norm Error: {np.round(100 * norm_rmse, 2)}%")

        self._predict()
        self.is_fit = True

    def _predict(self):
        """Predict User's missing items using NNMF with stochastic gradient descent"""

        # user x factor * factor item + biases
        predictions = self.user_vecs @ self.item_vecs
        predictions = (
            (predictions.T + self.user_bias).T + self.item_bias + self.global_bias
        )
        if self.clip_predictions:
            predictions = self._clip_predictions(predictions)
        self.predictions = pd.DataFrame(
            predictions, index=self.data.index, columns=self.data.columns
        )


class BPMF(BaseNMF):
    """
    Bayesian probabilistic matrix factorization decomposes a users x items matrix into user and item factors like the `NNMF` models, but places priors on the factors and averages predictions over posterior samples instead of returning a single point estimate.

    This has two practical consequences. The amount of regularization is learned from the data, so there are no regularization hyper-parameters to tune and fitting more factors than the data support is far less harmful. And every prediction comes with an uncertainty estimate, available after fitting in `.posterior_std`, `.predictive_std`, and via `.prediction_interval()`.

    Training is performed via Gibbs sampling following Salakhutdinov & Mnih, 2008: https://www.cs.toronto.edu/~amnih/papers/bpmf.pdf, with two differences: ratings are standardized internally, and the observation noise is sampled rather than fixed so the model adapts to any rating scale.

    **Note**: the uncertainty estimates assume every training rating is an independent observation. Fitting with `dilate_by_nsamples` breaks that assumption, because dilation fills in neighbouring time-points with copies of the observed ratings. Predictions still benefit from dilation, but the intervals become too narrow, increasingly so with larger dilation.

    Unlike the `NNMF` models, factors are not constrained to be non-negative, `random_state` fully controls the fit, and there is no convergence criterion: the sampler always runs `burn_in + n_samples` sweeps.

    By default four independent chains are run and pooled (`n_chains`). Predictions and uncertainty come from all of them, and `.rhat` shows for every prediction how far the chains disagree (the Gelman-Rubin statistic; values above about 1.1 mean the chains settled on different answers). Factors can be rotated differently in each chain, so `.user_vecs` and `.item_vecs` come from the first chain only.
    """

    def __init__(
        self, data, mask=None, n_mask_items=None, verbose=True, random_state=None
    ):
        """
        Args:
            data (pd.DataFrame): users x items dataframe
            mask (pd.DataFrame, optional): A boolean dataframe used to split the data into 'observed' and 'missing' datasets. Defaults to None.
            n_mask_items (int/float, optional): number of items to mask out, while the rest are treated as observed; Defaults to None.
            random_state (None, int, RandomState): a seed or random state used for all internal random operations, including the sampler. Passing None will generate a new random seed. Default None.
            verbose (bool; optional): print any initialization warnings; Default True

        """
        super().__init__(
            data, mask, n_mask_items, random_state=random_state, verbose=verbose
        )
        self.n_factors = None
        self.n_chains = None
        self.posterior_std = None
        self.predictive_std = None
        self.rhat = None

    def __repr__(self):
        return f"{super().__repr__()[:-1]}, n_factors={self.n_factors})"

    def fit(
        self,
        n_factors=None,
        n_samples=200,
        burn_in=100,
        n_chains=4,
        verbose=False,
        dilate_by_nsamples=None,
        clip_predictions=True,
        clip_range=None,
        temporal_order=None,
        user_noise=False,
        **kwargs,
    ):
        """
        Fit a Bayesian probabilistic matrix factorization model using Gibbs sampling.

        Args:
            n_factors (int, optional): number of factors to learn. Defaults to None which, like the `NNMF` models, uses all factors (the smaller of the number of users and items), but capped at 50 because the cost of each sweep grows with the cube of the number of factors. Surplus factors are shrunk by the priors, so they cost time rather than accuracy.
            n_samples (int, optional): number of posterior samples to average over. Defaults to 200.
            burn_in (int, optional): number of initial sweeps to discard before collecting samples. Defaults to 100.
            n_chains (int, optional): number of independent chains to run and pool. On sparse or spiky data the posterior can have several modes, and a single chain tends to stay in one however long it runs; pooling chains averages over them, which makes predictions more accurate and intervals better calibrated. Chains run one after another, so fitting time grows in proportion. Agreement between chains is available afterwards in `.rhat`. Defaults to 4.
            verbose (bool, optional): print information about sampling. Defaults to False.
            dilate_by_nsamples (int, optional): How many items to dilate by prior to training. Defaults to None.
            clip_predictions (bool, optional): clip predictions to the rating range. Defaults to True.
            clip_range (tuple, optional): explicit (min, max) bounds to clip to, e.g. the full rating scale. Defaults to None which uses the min and max of the observed (training) ratings.
            temporal_order (int, optional): for time-series data whose items are equally spaced time-points. 1 gives neighbouring time-points similar factors (a random walk); 2 makes factors change at a similar rate from one time-point to the next, which is smoother. The amount of smoothing is learned from the data. This is an alternative to `dilate_by_nsamples` that does not create extra training data. Defaults to None which treats items as exchangeable.
            user_noise (bool, optional): learn a separate noise level for every user rather than one shared value. Each user's noise is estimated as a deviation from a group-level distribution, so users with few ratings are pulled toward the group. Users with noisier ratings then count for less when learning about items, and their predictions get wider intervals. Per-user estimates are available afterwards in `.user_noise_std`. Defaults to False.
        """

        # Call parent fit which acts as a guard for non-masked data
        super().fit()
        self._warn_unused_fit_kwargs(kwargs)

        n_users, n_items = self.data.shape
        self._check_n_factors(n_factors, n_users, n_items)
        for name, value in [
            ("n_samples", n_samples),
            ("burn_in", burn_in),
            ("n_chains", n_chains),
        ]:
            if not isinstance(value, (int, np.integer)) or value < (
                0 if name == "burn_in" else 1
            ):
                raise ValueError(
                    f"{name} must be a non-negative integer (n_samples and n_chains > 0)"
                )

        if n_factors is None:
            n_factors = min([50, n_users, n_items])

        self.n_factors = n_factors
        self.n_samples = n_samples
        self.burn_in = burn_in
        self._set_clipping(clip_predictions, clip_range)

        # Perform dilation if requested
        self.dilate_mask(n_samples=dilate_by_nsamples)

        # Standardize the training ratings so the priors mean the same thing on any rating scale
        X = self.masked_data.to_numpy(dtype=np.float64)
        M = np.isfinite(X)
        self._center = X[M].mean()
        scale = X[M].std()
        self._scale = scale if scale > 0 else 1.0
        R = np.where(M, (X - self._center) / self._scale, 0.0)

        self.temporal_order = temporal_order

        self.n_chains = n_chains
        out = run_chains(
            bpmf_gibbs,
            n_chains,
            self.random_state,
            R,
            M.astype(np.float64),
            n_factors,
            n_samples,
            burn_in,
            verbose=verbose,
            temporal_order=temporal_order,
            user_noise=user_noise,
        )

        # Save outputs to model, converting back to the original rating scale
        # Factors are oriented like NNMF_sgd: user x factor, factor x item
        self.user_vecs, self.item_vecs = out["U"], out["V"].T
        self._pred_mean = out["pred_mean"] * self._scale + self._center
        self.noise_std = np.sqrt(np.mean(out["noise_var"])) * self._scale
        self.user_noise_std = (
            pd.Series(
                np.sqrt(out["noise_var"]) * self._scale,
                index=self.data.index,
                name="noise_std",
            )
            if user_noise
            else None
        )
        self.noise_precision_history = out["alpha_history"]
        self.error_history = out["rmse_history"] * self._scale / self.data_range
        train_error = (self._pred_mean - X)[M]
        self._norm_rmse = np.sqrt(np.mean(train_error**2)) / self.data_range
        # There is no convergence criterion for a sampler; inspect .plot_learning() instead
        self.converged = None

        posterior_std = np.sqrt(out["pred_var"]) * self._scale
        noise_var = np.reshape(out["noise_var"], (-1, 1))
        predictive_std = np.sqrt(out["pred_var"] + noise_var) * self._scale
        self.posterior_std = pd.DataFrame(
            posterior_std, index=self.data.index, columns=self.data.columns
        )
        self.predictive_std = pd.DataFrame(
            predictive_std, index=self.data.index, columns=self.data.columns
        )
        self.rhat = (
            None
            if out["rhat"] is None
            else pd.DataFrame(
                out["rhat"], index=self.data.index, columns=self.data.columns
            )
        )

        if verbose:
            print(f"\n\tFinal Norm Error: {np.round(100 * self._norm_rmse, 2)}%")
            print(f"\tEstimated noise SD: {np.round(self.noise_std, 3)}")
            if self.rhat is not None:
                print(
                    f"\tPredictions where chains disagree (R-hat > 1.1): {np.round(100 * np.mean(out['rhat'] > 1.1), 1)}%"
                )

        self._predict()
        self.is_fit = True

    def _predict(self):
        """Predict users' missing items using the posterior mean over Gibbs samples"""

        predictions = self._pred_mean
        if self.clip_predictions:
            predictions = self._clip_predictions(predictions)
        self.predictions = pd.DataFrame(
            predictions, index=self.data.index, columns=self.data.columns
        )

    def slow_features(self, n_components=None, variance=0.99):
        """
        Summarize the timescales in a fitted model of time-series data, where the items are consecutive time-points, using slow feature analysis (Wiskott & Sejnowski, 2002).

        The model's predicted rating curves are re-expressed as a set of uncorrelated, unit-variance time courses ordered from the slowest changing to the fastest. Unlike `.item_vecs`, whose factors can be mixed arbitrarily without changing the predictions, these are computed from the predictions themselves, so they are a property of the fit. Most useful after fitting with `temporal_order`, which removes rating noise from the predicted curves; with noisy curves every component looks faster than it is.

        Args:
            n_components (int, optional): number of time courses to return. Defaults to None which keeps as many as are needed to explain `variance` of the predicted curves.
            variance (float, optional): proportion of the variance in the predicted curves to keep when `n_components` is None. Defaults to 0.99.

        Returns:
            dict: with keys
                'features': time-points x components dataframe of time courses, slowest first
                'components': per-component summary; 'autocorrelation' is the correlation between neighbouring time-points, 'timescale' is the number of time-points over which that correlation decays to 1/e, and 'variance' is the share of variance in the predicted curves it carries
                'weights': users x components dataframe; each user's predicted curve is their mean plus their weights times the features
                'users': per-user summary of how slowly their own predicted curve changes, with the same 'autocorrelation' and 'timescale' columns, plus 'slow_share', the share of their curve's variance carried by the slower half of the components
        """

        if not self.is_fit:
            raise ValueError("Model must be fit before computing slow features")
        if isinstance(self.data.columns, pd.MultiIndex):
            raise NotImplementedError("slow_features is only available for BPMF")

        curves = self._pred_mean - self._pred_mean.mean(axis=1, keepdims=True)
        n_times = curves.shape[1]
        _, sing, vt = np.linalg.svd(curves, full_matrices=False)
        explained = sing**2 / np.sum(sing**2)
        if n_components is None:
            n_components = int(np.searchsorted(np.cumsum(explained), variance) + 1)
        n_components = min(n_components, int(np.sum(sing > sing[0] * 1e-8)))
        # Unit-variance, uncorrelated time courses spanning the predicted curves
        white = vt[:n_components].T * np.sqrt(n_times)
        steps = np.diff(white, axis=0)
        slowness, rotation = np.linalg.eigh(steps.T @ steps / len(steps))
        features = white @ rotation
        weights = curves @ features / n_times

        def describe(mean_sq_step):
            # For a unit-variance series the mean squared step is 2 * (1 - lag-1 autocorrelation)
            autocorr = 1 - mean_sq_step / 2
            with np.errstate(divide="ignore", invalid="ignore"):
                timescale = np.where(autocorr > 0, -1 / np.log(autocorr), 0.0)
            return autocorr, timescale

        names = [f"slow_{i + 1}" for i in range(n_components)]
        autocorr, timescale = describe(slowness)
        components = pd.DataFrame(
            {
                "autocorrelation": autocorr,
                "timescale": timescale,
                "variance": np.sum(weights**2, axis=0) / np.sum(curves**2) * n_times,
            },
            index=names,
        )
        kept = np.sum(weights**2, axis=1)
        user_autocorr, user_timescale = describe(weights**2 @ slowness / kept)
        users = pd.DataFrame(
            {
                "autocorrelation": user_autocorr,
                "timescale": user_timescale,
                "slow_share": np.sum(weights[:, : (n_components + 1) // 2] ** 2, axis=1)
                / kept,
            },
            index=self.data.index,
        )
        return {
            "features": pd.DataFrame(features, index=self.data.columns, columns=names),
            "components": components,
            "weights": pd.DataFrame(weights, index=self.data.index, columns=names),
            "users": users,
        }

    def prediction_interval(self, level=0.95, kind="predictive"):
        """
        Get an interval around each prediction using a normal approximation to the posterior.

        Args:
            level (float, optional): probability mass the interval should cover. Defaults to 0.95.
            kind (str, optional): 'predictive' for where a new rating is expected to fall, which includes rating noise, or 'posterior' for uncertainty about the underlying noise-free rating. Defaults to 'predictive'.

        **Note**: 'predictive' intervals are well calibrated regardless of `n_factors`. 'posterior' intervals are only calibrated when `n_factors` is close to the true number of factors. With surplus factors some rating noise is attributed to the factors, which makes 'posterior' intervals wider than they should be.

        Returns:
            tuple: (lower, upper) user x item dataframes, clipped the same way as the predictions
        """

        if not self.is_fit:
            raise ValueError("Model has not been fit!")
        if not 0 < level < 1:
            raise ValueError("level must be between 0 and 1")
        if kind not in ["predictive", "posterior"]:
            raise ValueError("kind must be one of 'predictive' or 'posterior'")

        std = self.predictive_std if kind == "predictive" else self.posterior_std
        half_width = norm.ppf(0.5 + level / 2) * std.to_numpy()
        lower, upper = self._pred_mean - half_width, self._pred_mean + half_width
        if self.clip_predictions:
            lower, upper = self._clip_predictions(lower), self._clip_predictions(upper)
        return tuple(
            pd.DataFrame(arr, index=self.data.index, columns=self.data.columns)
            for arr in (lower, upper)
        )


class BPTF(BPMF):
    """
    Bayesian probabilistic tensor factorization extends `BPMF` to data with a third dimension: the same users rating the same items in several *contexts*, e.g. several emotions, several questions about each stimulus, or several sessions. Each rating is modeled as a sum over factors of the product of a user, an item, and a context loading (a CP decomposition), so what is learned about a user or item in one context informs predictions in the others.

    Data are passed as a dictionary of users x items dataframes, one per context, which must all share the same users and items. Internally, and in every dataframe the model returns (`.predictions`, `.mask`, `.posterior_std`, etc), the tensor is laid out as a single users x (context, item) dataframe with two-level columns. This keeps masking, scoring, and plotting identical to the other models. Use `.predictions[context]` to get the users x items predictions for one context.

    As in `BPMF`, several chains are run and pooled (`n_chains`, default 4), `.rhat` reports how far they disagree for each prediction, and the factors (`.user_vecs`, `.item_vecs`, `.context_vecs`) come from the first chain.

    Ratings are standardized separately within each context and each context has its own noise level, so contexts can be on different scales. Because of that, overall error metrics from `.score()` and `.summary()` mix scales; prefer `.score_by_context()`.

    The implementation follows Xiong et al., 2010: https://www.cs.cmu.edu/~jgc/publication/PublicationPDF/Temporal_Collaborative_Filtering_With_Bayesian_Probabilidtic_Tensor_Factorization.pdf, without their temporal smoothness prior. Dilation is not supported.
    """

    def __init__(
        self, data, mask=None, n_mask_items=None, verbose=True, random_state=None
    ):
        """
        Args:
            data (dict/pd.DataFrame): dictionary of users x items dataframes keyed by context, or a single users x (context, item) dataframe with two-level columns
            mask (dict/pd.DataFrame, optional): boolean mask(s) in the same layout as data, used to split the data into 'observed' and 'missing' datasets. Defaults to None.
            n_mask_items (int/float, optional): number of (context, item) combinations to mask out per user, while the rest are treated as observed; Defaults to None.
            random_state (None, int, RandomState): a seed or random state used for all internal random operations, including the sampler. Passing None will generate a new random seed. Default None.
            verbose (bool; optional): print any initialization warnings; Default True

        """
        data = self._to_wide(data, "data")
        if mask is not None:
            mask = self._to_wide(mask, "mask")
            if not (
                mask.columns.equals(data.columns) and mask.index.equals(data.index)
            ):
                raise ValueError(
                    "mask must have the same users, contexts, and items as data"
                )
        super().__init__(
            data, mask, n_mask_items, random_state=random_state, verbose=verbose
        )
        self.contexts = list(data.columns.levels[0])
        self.n_contexts = len(self.contexts)
        self.n_items = data.shape[1] // self.n_contexts
        self.context_vecs = None

    @staticmethod
    def _to_wide(data, name):
        """Validate a dict of users x items dataframes, or an already-wide dataframe, and return a users x (context, item) dataframe sorted by context then item"""

        if isinstance(data, dict):
            if not all(isinstance(elem, pd.DataFrame) for elem in data.values()):
                raise ValueError(
                    f"every value in the {name} dictionary must be a pandas dataframe"
                )
            first = next(iter(data.values()))
            for context, elem in data.items():
                if not elem.index.equals(first.index) or set(elem.columns) != set(
                    first.columns
                ):
                    raise ValueError(
                        f"context {context!r} does not have the same users and items as the other contexts in {name}"
                    )
            data = pd.concat(data, axis=1)
        if not isinstance(data, pd.DataFrame) or data.columns.nlevels != 2:
            raise ValueError(
                f"{name} must be a dictionary of users x items dataframes or a dataframe with (context, item) columns"
            )
        data = data.sort_index(axis=1)
        data.columns = data.columns.remove_unused_levels()
        contexts, items = data.columns.levels
        if not data.columns.equals(pd.MultiIndex.from_product([contexts, items])):
            raise ValueError(
                f"every context in {name} must contain every item exactly once"
            )
        data.columns.names = ["Context", data.columns.names[1] or "Item"]
        return data

    def __repr__(self):
        return f"{super().__repr__()[:-1]}, n_contexts={self.n_contexts})"

    def fit(
        self,
        n_factors=None,
        n_samples=200,
        burn_in=100,
        n_chains=4,
        verbose=False,
        dilate_by_nsamples=None,
        clip_predictions=True,
        clip_range=None,
        temporal_order=None,
        **kwargs,
    ):
        """
        Fit a Bayesian probabilistic tensor factorization model using Gibbs sampling.

        Args:
            n_factors (int, optional): number of factors to learn. Defaults to None which uses 20, or the number of users or items if either is smaller. The default is larger than for `BPMF` because the same factors have to describe every context. Too few factors is the main way this model underperforms fitting each context separately, so if in doubt use more.
            n_samples (int, optional): number of posterior samples to average over. Defaults to 200.
            burn_in (int, optional): number of initial sweeps to discard before collecting samples. Defaults to 100.
            n_chains (int, optional): number of independent chains to run and pool. On sparse or spiky data the posterior can have several modes, and a single chain tends to stay in one however long it runs; pooling chains averages over them, which makes predictions more accurate and intervals better calibrated. Chains run one after another, so fitting time grows in proportion. Agreement between chains is available afterwards in `.rhat`. Defaults to 4.
            verbose (bool, optional): print information about sampling. Defaults to False.
            dilate_by_nsamples (None): not supported; present for consistency with other models.
            clip_predictions (bool, optional): clip predictions to the rating range. Defaults to True.
            clip_range (tuple, optional): explicit (min, max) bounds to clip every context to. Defaults to None which uses the min and max of the observed (training) ratings within each context.
            temporal_order (int, optional): for data whose items are equally spaced time-points, e.g. several emotions rated continuously over the same film. 1 gives neighbouring time-points similar factors (a random walk); 2 makes factors change at a similar rate from one time-point to the next, which is smoother. The time courses are shared by all contexts and the amount of smoothing is learned from the data. Defaults to None which treats items as exchangeable.
        """

        # Call parent fit which acts as a guard for non-masked data
        Base.fit(self)
        if dilate_by_nsamples is not None:
            raise NotImplementedError("BPTF does not support dilation")

        self._warn_unused_fit_kwargs(kwargs)

        n_users, n_contexts, n_items = self.n_users, self.n_contexts, self.n_items
        self.temporal_order = temporal_order
        self._check_n_factors(n_factors, n_users, n_items)
        for name, value in [
            ("n_samples", n_samples),
            ("burn_in", burn_in),
            ("n_chains", n_chains),
        ]:
            if not isinstance(value, (int, np.integer)) or value < (
                0 if name == "burn_in" else 1
            ):
                raise ValueError(
                    f"{name} must be a non-negative integer (n_samples and n_chains > 0)"
                )

        if n_factors is None:
            n_factors = min([20, n_users, n_items])

        self.n_factors = n_factors
        self.n_samples = n_samples
        self.burn_in = burn_in
        self._set_clipping(clip_predictions, clip_range)

        # Columns are sorted by context then item, so the wide layout reshapes directly to users x contexts x items
        shape = (n_users, n_contexts, n_items)
        X = self.masked_data.to_numpy(dtype=np.float64).reshape(shape)
        M = np.isfinite(X)
        if not M.any(axis=(0, 2)).all():
            raise ValueError("every context needs at least one observed rating")

        # Standardize within context so contexts on different scales contribute equally
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            center = np.nanmean(X, axis=(0, 2), keepdims=True)
            scale = np.nanstd(X, axis=(0, 2), keepdims=True)
        scale[scale == 0] = 1.0
        R = np.where(M, (X - center) / scale, 0.0)

        self.n_chains = n_chains
        out = run_chains(
            bptf_gibbs,
            n_chains,
            self.random_state,
            R,
            M.astype(np.float64),
            n_factors,
            n_samples,
            burn_in,
            verbose=verbose,
            temporal_order=temporal_order,
        )

        def to_frame(arr):
            return pd.DataFrame(
                arr.reshape(n_users, -1),
                index=self.data.index,
                columns=self.data.columns,
            )

        # Save outputs to model, converting back to each context's rating scale
        self.user_vecs, self.item_vecs = out["U"], out["V"].T
        self.context_vecs = pd.DataFrame(out["T"], index=self.contexts)
        self._pred_mean = (out["pred_mean"] * scale + center).reshape(n_users, -1)
        self.noise_std = pd.Series(
            np.sqrt(out["noise_var"]) * scale.ravel(), index=self.contexts
        )
        # Contexts can be on different scales, so training error is tracked in standardized units
        self.error_history = out["rmse_history"]
        self._norm_rmse = np.sqrt(np.mean((out["pred_mean"] - R)[M] ** 2))
        self.converged = None
        self.posterior_std = to_frame(np.sqrt(out["pred_var"]) * scale)
        noise_var = out["noise_var"][None, :, None]
        self.predictive_std = to_frame(np.sqrt(out["pred_var"] + noise_var) * scale)
        self.rhat = None if out["rhat"] is None else to_frame(out["rhat"])

        self._predict()
        self.is_fit = True

    def _clip_predictions(self, predictions):
        """Clip predictions to `self.clip_range` if set, otherwise to the range of the observed (training) ratings within each context."""

        if self.clip_range is not None:
            return np.clip(predictions, *self.clip_range)
        observed = self.data[self.mask]
        lo = observed.T.groupby(level=0).min().min(axis=1).to_numpy()
        hi = observed.T.groupby(level=0).max().max(axis=1).to_numpy()
        return np.clip(
            predictions, np.repeat(lo, self.n_items), np.repeat(hi, self.n_items)
        )

    def score_by_context(self, metric="rmse", dataset="missing", actual=None):
        """
        Score each context separately. Each score is the mean over users of that user's score within the context.

        Args:
            metric (str; optional): one of 'rmse', 'mse', 'mae' or 'correlation'; Default 'rmse'.
            dataset (str; optional): one of 'observed', 'missing' or 'full'. Default 'missing'.
            actual (dict/pd.DataFrame, None; optional): data to score against in the same layout as the input data; Default is None which uses the data provided when the model was initialized

        Returns:
            pd.Series: one score per context
        """

        if not self.is_fit:
            raise ValueError("You must fit() model first before using this method.")
        model_actual, pred = self._retrieve_predictions(dataset)
        actual = model_actual if actual is None else self._to_wide(actual, "actual")
        if actual is None:
            raise ValueError(
                "Cannot score predictions on missing values because no ground truth was observed"
            )
        scores = {}
        for context in self.contexts:
            a, p = actual[context].to_numpy(), pred[context].to_numpy()
            error = p - a
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                if metric == "rmse":
                    by_user = np.sqrt(np.nanmean(error**2, axis=1))
                elif metric == "mse":
                    by_user = np.nanmean(error**2, axis=1)
                elif metric == "mae":
                    by_user = np.nanmean(np.abs(error), axis=1)
                elif metric == "correlation":
                    by_user = (
                        pd.DataFrame(a).corrwith(pd.DataFrame(p), axis=1).to_numpy()
                    )
                else:
                    raise ValueError(
                        "metric must be one of 'rmse', 'mse', 'mae', or 'correlation'"
                    )
                scores[context] = np.nanmean(by_user)
        return pd.Series(scores, name=f"{metric}_{dataset}")
