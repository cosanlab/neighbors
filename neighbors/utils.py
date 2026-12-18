"""
Utility functions and helpers
"""

import numbers
import os
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial.distance import pdist, squareform

__all__ = [
    "create_user_item_matrix",
    "invert_user_item_matrix",
    "get_size_in_mb",
    "get_sparsity",
    "nanpdist",
    "create_sparse_mask",
    "estimate_performance",
    "tune_hyperparameters",
    "flatten_dataframe",
    "unflatten_dataframe",
    "split_train_test",
    "check_random_state",
]


def check_random_state(seed):
    """
    Turn seed into a np.random.RandomState instance, lifted directly from sklearn to avoid a heavy dependency for one function.

    Olivier Grisel, Andreas Mueller, Lars, Alexandre Gramfort, Gilles Louppe, Peter Prettenhofer, … Eustache. (2021, January 19). scikit-learn/scikit-learn: scikit-learn 0.24.1 (Version 0.24.1). Zenodo. http://doi.org/10.5281/zenodo.4450597

    Args:
        seed (None, int, RandomState): If seed is None, return the RandomState singleton used by np.random. If seed is an int, return a new RandomState instance seeded with seed. If seed is already a RandomState instance, return it.
        Otherwise raise ValueError.
    """

    if seed is None or seed is np.random:
        return np.random.mtrand._rand
    if isinstance(seed, numbers.Integral):
        return np.random.RandomState(seed)
    if isinstance(seed, np.random.RandomState):
        return seed
    raise ValueError(
        f"{seed!r} cannot be used to seed a numpy.random.RandomState instance"
    )


def invert_user_item_matrix(df):
    """
    Reshapes a user x item matrix back into a longform dataframe with "User", "Item" and "Rating" columns. Convenience function to undo a call to `create_user_item_matrix`. Dataframe must have an index name of 'Users' and a columns name of 'Items'.

    Args:
        df (pd.DataFrame): user x item dataframe, e.g. the output of a call to `create_user_by_item_matrix`

    Returns:
        pd.DataFrame: longform dataframe with "User", "Item", "Rating" columns
    """

    if df.index.name != "User" or df.columns.name != "Item":
        raise TypeError(
            "input should be a user x item matrix with appropriately named columns and rows"
        )
    return df.reset_index().melt(id_vars="User", value_name="Rating")


def create_user_item_matrix(df, columns=None, force_float=True, errors="raise"):
    """Convert a longform dataframe containing columns with unique user ids, item ids, and ratings into a user x item wide matrix

    Args:
        df (Dataframe): input dataframe
        columns (list): list of length 3 with dataframe columns to use for reshaping. The first value should reflect unique individual identifier ("User"), the second a unique item identifier (e.g. "Item"), and the last the rating made by the individual on that item ("Rating"). Defaults to ["User", "Item", "Rating"]
        force_float (bool): force the resulting output to be float data types with errors being set to NaN; Default True
        errors (string): how to handle errors in pd.to_numeric; Default 'raise'

    Return:
        pd.DataFrame: user x item rating Dataframe

    """

    if not isinstance(df, pd.DataFrame):
        raise ValueError("df must be pandas instance")
    if columns is None:
        columns = ["User", "Item", "Rating"]
    if not all([x in df.columns for x in columns]):
        raise ValueError(
            f"df is missing some or all of the following columns: {columns}"
        )

    ratings = df[columns]
    ratings = ratings.pivot(index=columns[0], columns=columns[1], values=columns[2])
    try:
        if force_float:
            ratings = ratings.apply(pd.to_numeric, errors=errors)
    except ValueError as e:
        print(
            "Auto-converting data to floats failed, probably because you have non-numeric data in some rows. You can set errors = 'coerce' to set these failures to NaN"
        )
        raise (e)
    ratings.index.name = "User"
    ratings.columns.name = "Item"

    return ratings


def get_size_in_mb(arr):
    """Calculates size of ndarray in megabytes"""
    if isinstance(arr, (np.ndarray, csr_matrix)):
        return arr.data.nbytes / 1e6
    else:
        raise TypeError("input must by a numpy array or scipy csr sparse matrix")


def get_sparsity(arr):
    """Calculates sparsity of ndarray (0 - 1)"""
    if isinstance(arr, np.ndarray):
        return 1 - (np.count_nonzero(arr) / arr.size)
    elif isinstance(arr, pd.DataFrame):
        return arr.isnull().sum().sum() / arr.size
    else:
        raise TypeError("input must be a numpy array")


# Can try to speed this up with numba, but lose support for pandas and scipy so we'd have to rewrite distance functions in numpy/python
def nanpdist(arr, metric="euclidean", return_square=True):
    """
    Just like scipy.spatial.distance.pdist or sklearn.metrics.pairwise_distances, but respects NaNs by only comparing the overlapping values from pairs of rows.

    Args:
        arr (np.ndarray): 2d array
        metric (str; optional): distance metric to use. Must be supported by scipy
        return_square (boo; optional): return a symmetric 2d distance matrix like sklearn instead of a 1d vector like pdist; Default True

    Return:
        np.ndarray: symmetric 2d array of distances
    """

    has_nans = pd.DataFrame(arr).isnull().any().any()
    if not has_nans:
        out = pdist(arr, metric=metric)
    else:
        nrows = arr.shape[0]
        out = np.zeros(nrows * (nrows - 1) // 2, dtype=float)
        mask = np.isfinite(arr)
        vec_mask = np.zeros(arr.shape[1], dtype=bool)
        k = 0
        for row1_idx in range(nrows - 1):
            for row2_idx in range(row1_idx + 1, nrows):
                vec_mask = np.logical_and(mask[row1_idx], mask[row2_idx])
                masked_row1, masked_row2 = (
                    arr[row1_idx][vec_mask],
                    arr[row2_idx][vec_mask],
                )
                out[k] = pdist(
                    np.vstack([masked_row1, masked_row2]), metric=metric
                ).item()
                k += 1

    if return_square:
        if out.ndim == 1:
            out = squareform(out)
    else:
        if out.ndim == 2:
            out = squareform(out)
    return out


def create_sparse_mask(data, n_mask_items=0.2, random_state=None):
    """
    Given a pandas dataframe create a boolean mask such that n_mask_items columns are `False` and the rest are `True`. Critically, each row is masked independently. This function does not alter the input dataframe.

    Args:
        data (pd.DataFrame): input dataframe
        n_train_items (float, optional): if an integer is passed its raw value is used. Otherwise if a float is passed its taken to be a (rounded) percentage of the total items. Defaults to 0.1 (10% of the columns of data).

    Raises:
        TypeError: [description]

    Returns:
        pd.DataFrame: boolean dataframe of same shape as data
    """

    if data.isnull().any().any():
        raise ValueError("data already contains NaNs and further masking is ambiguous!")

    if isinstance(n_mask_items, (float, np.floating)) and 1 >= n_mask_items > 0:
        n_false_items = int(np.round(data.shape[1] * n_mask_items))

    elif isinstance(n_mask_items, (int, np.integer)):
        n_false_items = n_mask_items

    else:
        raise TypeError(
            f"n_train_items must be an integer or a float between 0-1, not {type(n_mask_items)} with value {n_mask_items}"
        )

    random = check_random_state(random_state)
    n_true_items = data.shape[1] - n_false_items
    mask = np.array([True] * n_true_items + [False] * n_false_items)
    mask = np.vstack(
        [
            random.choice(mask, replace=False, size=mask.shape)
            for _ in range(data.shape[0])
        ]
    )
    out = pd.DataFrame(mask, index=data.index, columns=data.columns)
    out.index.name = data.index.name
    out.columns.name = data.columns.name
    return out


def flatten_dataframe(data: pd.DataFrame) -> np.ndarray:
    """
    Given a 2d dataframe return a numpy array of arrays organized as (row_idx, col_idx, val). This function is analgous to numpy.ravel or numpy.flatten for arrays, with the addition of the row and column indices for each value

    Args:
        data (pd.DataFrame): input dataframe

    Returns:
        np.ndarray: arrayo of row, column, value triplets
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("input must be a pandas dataframe")

    out = zip(product(data.index, data.columns), data.to_numpy().ravel(), strict=False)
    return np.array([(elem[0][0], elem[0][1], elem[1]) for elem in out])


def unflatten_dataframe(
    data: np.ndarray,
    like_dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reverse a flatten_dataframe operation to reconstruct the original unflattened dataframe

    Args:
        data (np.ndarray): n_items x 3 numpy array where columns represent row_idx, col_idx, and val at the location.
        index_name (str; optional): Name of rows; Default None
        columns_name (str; optional): Name of columns; Default None
        column_order (iterable; optional): Order of columns; Default lexiographic order based on input array
        row_order (iterable; optional): Order of rows; Default lexiographic order based on input array

    Returns:
        pd.DataFrame: original unflattened dataframe
    """

    if not isinstance(data, np.ndarray):
        raise TypeError("input should be a numpy array")
    if not isinstance(like_dataframe, pd.DataFrame):
        raise TypeError("like_dataframe should be a pandas dataframe")

    out = np.empty((like_dataframe.shape[0], like_dataframe.shape[1]))
    out[:] = np.nan
    out = pd.DataFrame(out, index=like_dataframe.index, columns=like_dataframe.columns)

    for elem in data:
        row = elem[0].astype(type(like_dataframe.index[0]))
        col = elem[1].astype(type(like_dataframe.columns[0]))
        out.loc[row, col] = float(elem[2])
    out.index.name = like_dataframe.index.name
    out.columns.name = like_dataframe.columns.name

    return out


def downsample_dataframe(data, n_samples, sampling_freq=None, target_type="samples"):
    """
    Down sample a dataframe

    Args:
        data (pd.DataFrame): input data
        n_samples (int): number of samples.
        sampling_freq (int/float, optional): sampling frequency of data in hz. Defaults to None.
        target_type (str, optional): how to downsample; must be one of "samples", "seconds" or "hz". Defaults to "samples".

    Returns:
        pd.DataFrame: downsampled input data
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas dataframe")
    if not isinstance(n_samples, int):
        raise TypeError("n_samples must be an integer")
    if target_type not in ["samples", "seconds", "hz"]:
        raise ValueError("target_type must be 'samples', 'seconds', or 'hz'")

    if target_type in ["seconds", "hz"] and (
        n_samples is None or sampling_freq is None
    ):
        raise ValueError(
            "if target_type = {target_type}, both sampling_freq and target must be provided"
        )

    if target_type == "seconds":
        n_samples = n_samples * sampling_freq
    elif target_type == "hz":
        n_samples = sampling_freq / n_samples
    else:
        n_samples = n_samples

    data = data.T
    idx = np.sort(np.repeat(np.arange(1, data.shape[0] / n_samples, 1), n_samples))
    if data.shape[0] > len(idx):
        idx = np.concatenate([idx, np.repeat(idx[-1] + 1, data.shape[0] - len(idx))])
    return data.groupby(idx).mean().T


def split_train_test(
    data: pd.DataFrame, n_folds: int = 10, shuffle=True, random_state=None
):
    """
    Custom train/test split generator for leave-one-fold out cross-validation. Given a user x item dataframe of dense or sparse data, generates n_folds worth of train/test split dataframes that have the same shape as data, but with non-overlapping values. This ensures that no user-item combination appears in both train and test splits. Useful for estimating out-of-sample performance. n_folds controls the train/test split ratio, e.g. n_folds = 5 means train = 4/5 (~80%); test = 1/5 (~20%)

    Args:
        data (pd.DataFrame): user x item dataframe
        n_folds (int, optional): number of train/test splits to generate. Defaults to 5.
        shuffle (bool, optional): randomize what user-item combinations appear in each split. If shuffle is True, folds will split in order of item user-item appearance; Default True
        random_state (int, None, numpy.random.mtrand.RandomState): random state for reproducibility; Default None

    Yields:
        (tuple): train, test dataframes for each fold with same shape as data
    """

    random_state = check_random_state(random_state)
    values = data.to_numpy(dtype=np.float64).ravel()
    # Shuffle the positions of the cells rather than the cells themselves. This makes the same random draws as shuffling an array with one row per cell, so a given random_state gives the same folds as it always has
    order = np.arange(len(values))
    if shuffle:
        random_state.shuffle(order)

    def to_frame(flat_values):
        return pd.DataFrame(
            flat_values.reshape(data.shape), index=data.index, columns=data.columns
        )

    start, stop = 0, 0
    for fold in range(n_folds):
        start = stop
        stop += len(values) // n_folds
        if fold < len(values) % n_folds:
            stop += 1

        test_cells = order[start:stop]
        train = values.copy()
        train[test_cells] = np.nan
        test = np.full(len(values), np.nan)
        test[test_cells] = values[test_cells]

        yield to_frame(train), to_frame(test)


def estimate_performance(
    algorithm,
    data: pd.DataFrame,
    n_iter: int = 10,
    n_folds: int = 10,
    n_mask_items: int | np.floating = 0.2,
    return_agg: bool = True,
    return_full_performance: bool = False,
    agg_stats: tuple = ("mean", "std"),
    fit_kwargs: dict | None = None,
    random_state=None,
    parallelize=False,
    timeit=True,
    verbose=False,
) -> pd.DataFrame:
    """
    Repeatedly fit a model with data to estimate performance. If input data is dense (contains no missing values) then this function will fit the model `n_iter` times after applying a different random mask each iteration according to `n_mask_items`. This is useful for testing how an algorithm *would have performed* given data of a specified sparsity.

    On the other hand, if input data is already sparse, no further masking will be performed and the data will instead be split into `n_folds` training and testing folds. Evaluation will be performed based on how well non-missing values in testing folds are recovered. **Note**: this *increases the sparsity* of the input dataset. The number of folds requested controls the additional sparsity of each train and test split. For example, with the default `n_folds=10`, each training split will contain 9/10 folds = ~90% of *observed values* (additional sparsity of 10%); each test split will contain 1/10 folds (~10% of *observed values*).

    Args:
        algorithm (neighbors.model): an uninitialized model, e.g. `Mean`
        data (pd.DataFrame): a users x item dataframe
        n_iter (int, optional): number of repetitions for dense data. Defaults to 10.
        n_folds (int, optional): number of folds for CV on sparse data. Defaults to 10.
        n_mask_items (int/float, optional): how much randomly sparsify dense data each iteration. Defaults to masking out 20% of observed values. **Ignored if input data is already sparse.**
        return_agg (bool, optional): Return mean and std over repetitions rather than the reptitions themselves Defaults to True.
        return_full_performance (bool, optional): return the performance against both "observed" and "missing" or just "missing" values if using dense data and `n_iter`. Likewise return performance of both "train" and "test" or just "test" splits if using sparse data and `n_folds`; Default False
        agg_stats (list): string names of statistics to compute over repetitions. Must be accepted by `pd.DataFrame.agg`; Default ('mean', 'std')
        fit_kwargs (dict, optional): A dictionary of arguments passed to the `.fit()` method of the model. Defaults to {}.
        random_state (None, int, RandomState): a seed or random state used for all internal random operations (e.g. random masking, cv splitting, etc). Passing None will generate a new random seed; Default None.
        parallelize (bool, optional): Use multiple *threads* to run n_iter or n_folds in parallel. To save memory and prevent data duplication, this does not use multiple *processes* like joblib. Some algorithms like `NNMF_sgd` can see significant speed-ups (2-3x) when `True`. Others, like `NNMF_mult` do not not gain much benefit or may even slow down. Default False.
        timeit (bool, option): include a column of estimation + prediction duration for each iteration/fold in the results. Ignored when return_agg=True; Default True.
        verbose (bool, optional): print information messages on execution; Default False.


    Returns:
        pd.DataFrame: aggregated or non-aggregated summary statistics
    """

    fit_kwargs = {} if fit_kwargs is None else fit_kwargs
    sparsity = get_sparsity(data)
    random_state = check_random_state(random_state)
    # Set max threads to the new default in Python 3.8
    max_threads = min(32, os.cpu_count() + 4)

    if sparsity == 0.0:
        # DENSE DATA so re-mask each iteration
        print(
            f"Data sparsity is {np.round(sparsity * 100, 2)}%. Using random masking..."
        )

        seeds = random_state.randint(np.iinfo(np.int32).max, size=n_iter)

        def _run_dense(
            i,
            algorithm,
            data,
            random_state,
            n_mask_items,
            return_full_performance,
            timeit,
            fit_kwargs,
        ):
            if timeit:
                start = time.time()
            model = algorithm(
                data=data,
                random_state=random_state,
                n_mask_items=n_mask_items,
                verbose=False,
            )
            model.fit(**fit_kwargs)
            # observed + missing
            if return_full_performance:
                results = model.summary(dataset=["missing", "observed"])
            # only missing
            else:
                results = model.summary(dataset="missing")
            results["iter"] = i + 1

            # Individual user results
            user_results = model.user_results
            user_results["iter"] = i + 1

            if timeit:
                stop = time.time()
                duration = stop - start
                results["duration"] = duration
            return results, user_results

        if parallelize:
            if verbose:
                print("Parallelizing across threads...")

            with ThreadPoolExecutor(max_threads) as threads:
                all_results = threads.map(
                    _run_dense,
                    range(n_iter),
                    [algorithm] * n_iter,
                    [data] * n_iter,
                    seeds,
                    [n_mask_items] * n_iter,
                    [return_full_performance] * n_iter,
                    [timeit] * n_iter,
                    [fit_kwargs] * n_iter,
                )
        else:
            all_results = map(
                _run_dense,
                range(n_iter),
                [algorithm] * n_iter,
                [data] * n_iter,
                seeds,
                [n_mask_items] * n_iter,
                [return_full_performance] * n_iter,
                [timeit] * n_iter,
                [fit_kwargs] * n_iter,
            )

        col_order = ["algorithm", "dataset", "iter", "group", "metric", "score"]
        user_agg_drop_col = ["iter"]
    else:
        # SPARSE DATA so split observed values according to n_folds
        print(
            f"Data sparsity is {np.round(sparsity * 100, 2)}%. Using cross-validation..."
        )

        def _run_sparse(
            i,
            train,
            test,
            algorithm,
            random_state,
            return_full_performance,
            timeit,
            fit_kwargs,
        ):
            if timeit:
                start = time.time()
            model = algorithm(data=train, random_state=random_state, verbose=False)
            model.fit(**fit_kwargs)
            test_results = model.summary(actual=test, dataset="full")
            test_results["cv_fold"] = i + 1
            test_results["dataset"] = test_results.dataset.map({"full": "test"})

            user_test_results = model.user_results
            user_test_results["cv_fold"] = i + 1
            user_test_results.columns = [
                "rmse_test",
                "mse_test",
                "mae_test",
                "correlation_test",
                "cv_fold",
            ]

            if return_full_performance:
                train_results = model.summary(dataset="full")
                train_results["cv_fold"] = i + 1
                train_results["dataset"] = train_results.dataset.map({"full": "train"})
                test_results = pd.concat(
                    [test_results, train_results], ignore_index=True
                )

                user_train_results = model.user_results
                user_train_results.columns = [
                    "rmse_train",
                    "mse_train",
                    "mae_train",
                    "correlation_train",
                ]
                user_test_results = pd.concat(
                    [user_train_results, user_test_results], axis=1
                )

            if timeit:
                stop = time.time()
                duration = stop - start
                test_results["duration"] = duration
            return test_results, user_test_results

        seeds = random_state.randint(np.iinfo(np.int32).max, size=n_folds)
        splits = list(split_train_test(data, n_folds, random_state=random_state))
        trains = [elem[0] for elem in splits]
        tests = [elem[1] for elem in splits]

        if parallelize:
            if verbose:
                print("Parallelizing across threads...")

            with ThreadPoolExecutor(max_threads) as threads:
                all_results = threads.map(
                    _run_sparse,
                    range(n_folds),
                    trains,
                    tests,
                    [algorithm] * n_folds,
                    seeds,
                    [return_full_performance] * n_folds,
                    [timeit] * n_folds,
                    [fit_kwargs] * n_folds,
                )
        else:
            all_results = map(
                _run_sparse,
                range(n_folds),
                trains,
                tests,
                [algorithm] * n_folds,
                seeds,
                [return_full_performance] * n_folds,
                [timeit] * n_folds,
                [fit_kwargs] * n_folds,
            )

        col_order = ["algorithm", "dataset", "cv_fold", "group", "metric", "score"]
        user_agg_drop_col = ["cv_fold"]

    # Collect results
    all_results = list(all_results)
    group_results = [elem[0] for elem in all_results]
    # Normalize the index name so downstream grouping works regardless of what the
    # input data's index was called (or if it was unnamed); see #38
    user_results = [
        elem[1].rename_axis(index="user").reset_index() for elem in all_results
    ]
    group_results = (
        pd.concat(group_results, ignore_index=True)
        .sort_values(by=["group", "dataset", "metric"])
        .reset_index(drop=True)
    )
    user_results = pd.concat(user_results, ignore_index=True)

    # Handle aggregation
    if return_agg:
        col_order = ["algorithm", "dataset", "group", "metric"] + list(agg_stats)
        group_results = (
            group_results.groupby(["algorithm", "dataset", "group", "metric"])
            .score.agg(agg_stats)
            .reset_index()
            .sort_values(by=["dataset", "group", "metric"])
            .reset_index(drop=True)[col_order]
        )
        user_results = (
            user_results.groupby("user").mean().drop(columns=user_agg_drop_col)
        )
        return group_results, user_results
    else:
        if timeit:
            col_order += ["duration"]
        return group_results[col_order], user_results


def _train_test_splits(data, n_iter, n_folds, n_mask_items, random_state):
    """Train/test dataframes for scoring a model out-of-sample, split the same way `estimate_performance` does: dense data are randomly masked `n_iter` times, sparse data have their observed values split into `n_folds` folds."""

    if get_sparsity(data) == 0.0:
        splits = []
        for _ in range(n_iter):
            mask = create_sparse_mask(data, n_mask_items, random_state=random_state)
            splits.append((data[mask], data[~mask]))
        return splits
    return list(split_train_test(data, n_folds, random_state=random_state))


def _fit_and_score(algorithm, train, test, fit_kwargs, metric, by_user, seed):
    """Fit a model to train and score its predictions against the held-out values in test. A fit that diverged scores NaN."""

    model = algorithm(data=train, random_state=seed, verbose=False)
    model.fit(**fit_kwargs)
    # Scoring skips missing predictions, so a diverged fit could otherwise be scored on whichever predictions happen to be finite
    if getattr(model, "error_is_nan", False):
        return np.nan
    score = model.score(metric=metric, dataset="full", actual=test, by_user=by_user)
    return float(np.nanmean(score)) if by_user else float(score)


def _best_combination(mean_scores, metric):
    """Index of the best mean score, treating combinations that failed to fit (NaN) as the worst"""

    if np.isnan(mean_scores).all():
        raise ValueError(
            "Every hyper-parameter combination failed to fit on at least one split"
        )
    if metric == "correlation":
        return int(np.nanargmax(mean_scores))
    return int(np.nanargmin(mean_scores))


def _search_grid(
    algorithm, splits, combinations, fit_kwargs, metric, by_user, seeds, run
):
    """Score every hyper-parameter combination on every split. Returns a combinations x splits array of scores."""

    tasks = [(c, s) for c in range(len(combinations)) for s in range(len(splits))]
    scores = run(
        lambda task: _fit_and_score(
            algorithm,
            splits[task[1]][0],
            splits[task[1]][1],
            {**fit_kwargs, **combinations[task[0]]},
            metric,
            by_user,
            # Every combination sees the same seed on a given split, so they are compared on equal footing
            seeds[task[1]],
        ),
        tasks,
    )
    return np.array(list(scores)).reshape(len(combinations), len(splits))


def tune_hyperparameters(
    algorithm,
    data: pd.DataFrame,
    param_grid: dict,
    metric: str = "rmse",
    by_user: bool = False,
    n_iter: int = 5,
    n_folds: int = 5,
    n_mask_items: int | np.floating = 0.2,
    fit_kwargs: dict | None = None,
    nested: bool = False,
    n_inner_folds: int = 5,
    random_state=None,
    parallelize: bool = False,
    verbose: bool = False,
) -> dict:
    """
    Choose `.fit()` arguments for a model (e.g. regularization strengths) by how well each candidate predicts held-out ratings. Every combination of the values in `param_grid` is fit and scored on the same train/test splits, and the combination with the best average score is returned.

    Splits are made the same way as in `estimate_performance`. If input data is dense (contains no missing values) it is randomly masked `n_iter` times according to `n_mask_items`, and models are scored on the masked-out values. If input data is already sparse, its observed values are split into `n_folds` folds, and models are scored on the held-out fold.

    **Note**: the score of the winning combination in `results` is an optimistic estimate of how well it will do on new data, because the same held-out values were used to pick it. The more combinations are compared and the fewer held-out ratings there are, the larger this optimism is. Use `nested=True` to also get an estimate that does not have this problem: each split's training data is itself split into `n_inner_folds` folds to choose a combination without looking at that split's test data, and only then is the chosen combination scored on the test data. This costs roughly `n_inner_folds` times as many fits. It also means combinations are chosen on *less* data than they will finally be fit to (a fraction `1 - 1 / n_inner_folds` of each training split), which on very sparse data can favor more regularization than the full data need; using more inner folds reduces this.

    Args:
        algorithm (neighbors.model): an uninitialized model, e.g. `NNMF_sgd`
        data (pd.DataFrame): a users x item dataframe
        param_grid (dict): maps names of `.fit()` arguments to lists of values to try, e.g. `{"user_fact_reg": [0, 0.01, 0.1], "item_fact_reg": [0, 0.01, 0.1]}`. Every combination is tried, so the number of fits is the product of the list lengths times the number of splits
        metric (str, optional): what to choose by, one of 'rmse', 'mse', 'mae' or 'correlation'. Defaults to 'rmse'.
        by_user (bool, optional): score each user separately and average over users, rather than scoring all held-out ratings together. Defaults to False.
        n_iter (int, optional): number of random maskings for dense data. Defaults to 5.
        n_folds (int, optional): number of folds for sparse data. Defaults to 5.
        n_mask_items (int/float, optional): how much to randomly sparsify dense data each iteration. Defaults to masking out 20% of observed values. **Ignored if input data is already sparse.**
        fit_kwargs (dict, optional): `.fit()` arguments to hold fixed for every combination. Defaults to {}.
        nested (bool, optional): also estimate out-of-sample performance of the whole procedure with nested cross-validation. Defaults to False.
        n_inner_folds (int, optional): number of folds each training split is divided into when `nested=True`. Defaults to 5.
        random_state (None, int, RandomState): a seed or random state used for all internal random operations (e.g. random masking, cv splitting, etc). Passing None will generate a new random seed; Default None.
        parallelize (bool, optional): Use multiple *threads* to run fits in parallel. Default False.
        verbose (bool, optional): print information messages on execution; Default False.

    Returns:
        dict: with keys
            'best_params': the combination with the best average score, as a dictionary that can be passed to `.fit()`
            'results': one row per combination with its 'mean' and 'std' score over splits and the number of splits on which it 'failed' to fit (e.g. diverged), best first. Combinations that failed on any split have a NaN mean and are never chosen
            'nested_scores': None unless `nested=True`, in which case one row per split with the combination chosen using only that split's training data and its 'score' on that split's test data. The mean of 'score' is the estimate of out-of-sample performance to report
    """

    if metric not in ["rmse", "mse", "mae", "correlation"]:
        raise ValueError("metric must be one of 'rmse', 'mse', 'mae', or 'correlation'")
    if not isinstance(param_grid, dict) or len(param_grid) == 0:
        raise ValueError(
            "param_grid must be a dictionary of .fit() argument names to lists of values"
        )
    param_grid = {
        name: [values]
        if isinstance(values, (str, numbers.Number)) or values is None
        else list(values)
        for name, values in param_grid.items()
    }
    if any(len(values) == 0 for values in param_grid.values()):
        raise ValueError("every argument in param_grid needs at least one value")
    fit_kwargs = {} if fit_kwargs is None else fit_kwargs
    overlap = set(param_grid) & set(fit_kwargs)
    if overlap:
        raise ValueError(
            f"{sorted(overlap)} appear in both param_grid and fit_kwargs. List an argument in only one of them"
        )

    random_state = check_random_state(random_state)
    names = list(param_grid)
    combinations = [
        dict(zip(names, values, strict=True))
        for values in product(*param_grid.values())
    ]
    splits = _train_test_splits(data, n_iter, n_folds, n_mask_items, random_state)
    seeds = random_state.randint(np.iinfo(np.int32).max, size=len(splits))
    if verbose:
        print(
            f"Comparing {len(combinations)} combinations on {len(splits)} splits ({len(combinations) * len(splits)} fits)"
        )

    def summarize(scores):
        # A plain mean is NaN for any combination that failed on at least one split, which is what keeps it from being chosen
        return scores.mean(axis=1), np.isnan(scores).sum(axis=1)

    with ThreadPoolExecutor(min(32, os.cpu_count() + 4) if parallelize else 1) as pool:
        run = pool.map if parallelize else map
        scores = _search_grid(
            algorithm, splits, combinations, fit_kwargs, metric, by_user, seeds, run
        )
        mean, failed = summarize(scores)
        best = _best_combination(mean, metric)

        nested_scores = None
        if nested:
            if verbose:
                print(
                    f"Nested cross-validation: repeating the comparison within each of {len(splits)} training splits using {n_inner_folds} folds"
                )
            rows = []
            for (train, test), seed in zip(splits, seeds, strict=True):
                inner_state = check_random_state(int(seed))
                inner_splits = list(
                    split_train_test(train, n_inner_folds, random_state=inner_state)
                )
                inner_seeds = inner_state.randint(
                    np.iinfo(np.int32).max, size=len(inner_splits)
                )
                inner_mean, _ = summarize(
                    _search_grid(
                        algorithm,
                        inner_splits,
                        combinations,
                        fit_kwargs,
                        metric,
                        by_user,
                        inner_seeds,
                        run,
                    )
                )
                chosen = combinations[_best_combination(inner_mean, metric)]
                # The test data only enter here, after the combination has been chosen
                score = _fit_and_score(
                    algorithm,
                    train,
                    test,
                    {**fit_kwargs, **chosen},
                    metric,
                    by_user,
                    seed,
                )
                rows.append({**chosen, "score": score})
            nested_scores = pd.DataFrame(rows)
            nested_scores.index.name = "split"

    results = pd.DataFrame(combinations)
    results["mean"], results["std"], results["failed"] = (
        mean,
        scores.std(axis=1),
        failed,
    )
    results = results.sort_values(
        by="mean", ascending=metric != "correlation", na_position="last", kind="stable"
    ).reset_index(drop=True)

    return {
        "best_params": combinations[best],
        "results": results,
        "nested_scores": nested_scores,
    }
