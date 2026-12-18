"""
Test utility functions
"""

import numpy as np
import pandas as pd
import pytest

from neighbors import (
    Mean,
    NNMF_sgd,
    create_sparse_mask,
    create_user_item_matrix,
    estimate_performance,
    flatten_dataframe,
    get_sparsity,
    invert_user_item_matrix,
    nanpdist,
    split_train_test,
    tune_hyperparameters,
    unflatten_dataframe,
)


def test_estimate_performance(simulate_wide_data):
    # DENSE DATA
    # 1) Only out-of-sample
    group_out, user_out = estimate_performance(Mean, simulate_wide_data, verbose=True)
    assert group_out.shape == (4 * 2, 6)
    assert user_out.shape == (50, 4)
    # 2) In and out-of-sample
    group_out, user_out = estimate_performance(
        Mean,
        simulate_wide_data,
        verbose=True,
        return_full_performance=True,
        parallelize=True,
    )
    assert group_out.shape == (4 * 2 * 2, 6)
    assert user_out.shape == (50, 8)
    missing = group_out.query("dataset == 'missing' and group =='all'")["mean"]
    observed = group_out.query("dataset == 'observed' and group =='all'")["mean"]
    # Make sure all missing scores are worse than observed
    for i, (o, m) in enumerate(zip(observed, missing, strict=False)):
        if i == 0:
            assert o > m
        else:
            assert o < m
    # 3) Non-aggregated out-of-sample, with timing info
    group_out, user_out = estimate_performance(
        Mean, simulate_wide_data, return_agg=False, verbose=True
    )
    assert group_out.shape == (4 * 2 * 10, 7)
    assert user_out.shape == (50 * 10, 6)

    # SPARSE DATA
    mask = create_sparse_mask(simulate_wide_data)
    masked_data = simulate_wide_data[mask]
    # 1) Only out-of-sample
    group_out, user_out = estimate_performance(Mean, masked_data, verbose=True)
    assert group_out.shape == (4 * 2, 6)
    assert user_out.shape == (50, 4)
    # 2) In and out-of-sample
    group_out, user_out = estimate_performance(
        Mean,
        simulate_wide_data,
        verbose=True,
        return_full_performance=True,
        parallelize=True,
    )
    assert group_out.shape == (4 * 2 * 2, 6)
    assert user_out.shape == (50, 8)
    test = group_out.query("dataset == 'test' and group =='all'")["mean"]
    train = group_out.query("dataset == 'train' and group =='all'")["mean"]
    # Make sure all test scores are worse than train
    for i, (o, m) in enumerate(zip(train, test, strict=False)):
        if i == 0:
            assert o > m
        else:
            assert o < m
    # 3) Non-aggregated out-of-sample, without timing info
    group_out, user_out = estimate_performance(
        Mean, masked_data, return_agg=False, verbose=True, timeit=False
    )
    assert group_out.shape == (4 * 2 * 10, 6)
    assert user_out.shape == (50 * 10, 6)


@pytest.mark.parametrize("index_name", [None, "User", "subject"])
def test_estimate_performance_any_index_name(simulate_wide_data, index_name):
    """estimate_performance should not require the input index to be named 'User' (issue #38)"""
    df = simulate_wide_data.rename_axis(index=index_name)

    # Dense path (random masking)
    group_out, user_out = estimate_performance(
        Mean, df, n_iter=2, verbose=False, timeit=False
    )
    assert user_out.shape[0] == df.shape[0]
    assert user_out.index.name == "user"

    # Sparse path (cross-validation)
    mask = create_sparse_mask(df, random_state=2)
    masked = df[mask]
    group_out, user_out = estimate_performance(
        Mean, masked, n_folds=2, verbose=False, timeit=False
    )
    assert user_out.shape[0] == df.shape[0]
    assert user_out.index.name == "user"


# TODO: Update this test to handle commented out lines. This is a pandas issue where going from long -> wide -> long leads pandas to sort columns rather than preserving the original column order
def test_create_and_invert_user_item_matrix(simulate_long_data, simulate_wide_data):
    rating = create_user_item_matrix(simulate_long_data)
    assert isinstance(rating, pd.DataFrame)
    assert rating.shape == (50, 100)
    # assert rating.equals(simulate_wide_data)

    inverted = invert_user_item_matrix(rating)
    assert inverted.shape == (50 * 100, 3)
    # assert inverted.equals(simulate_long_data)

    renamed = simulate_long_data.rename(
        columns={"User": "A", "Item": "B", "Rating": "C"}
    )
    rating = create_user_item_matrix(renamed, columns=["A", "B", "C"])
    assert isinstance(rating, pd.DataFrame)
    assert rating.shape == (50, 100)


def test_nanpdist(simulate_wide_data):
    # Non-nan data should behave like pdist
    out = nanpdist(simulate_wide_data.to_numpy())
    assert out.ndim == 2
    assert np.allclose(out, out.T, rtol=1e-05, atol=1e-08)
    out = nanpdist(simulate_wide_data.to_numpy(), return_square=False)
    assert out.ndim == 1

    # Now mask it
    mask = np.random.choice([0, 1], size=simulate_wide_data.shape)
    df = simulate_wide_data * mask
    df = df.replace({0: np.nan})

    out = nanpdist(df.to_numpy())
    assert out.ndim == 2
    assert np.allclose(out, out.T, rtol=1e-05, atol=1e-08)
    out = nanpdist(df.to_numpy(), return_square=False)
    assert out.ndim == 1

    calc_corr_mat = 1 - nanpdist(df.to_numpy(), metric="correlation")
    pd_corr_mat = df.T.corr(method="pearson").to_numpy()
    assert np.allclose(calc_corr_mat, pd_corr_mat)


def test_create_sparse_mask(simulate_wide_data):
    mask = create_sparse_mask(simulate_wide_data, n_mask_items=0.1)
    expected_items = int(simulate_wide_data.shape[1] * (1 - 0.10))
    assert mask.shape == simulate_wide_data.shape
    assert all(mask.sum(1) == expected_items)
    assert mask.index.name == simulate_wide_data.index.name
    assert mask.columns.name == simulate_wide_data.columns.name

    mask = create_sparse_mask(simulate_wide_data, n_mask_items=19)
    assert mask.shape == simulate_wide_data.shape
    expected_items = int(simulate_wide_data.shape[1] - 19)
    assert all(mask.sum(1) == expected_items)
    assert mask.index.name == simulate_wide_data.index.name
    assert mask.columns.name == simulate_wide_data.columns.name

    masked_data = simulate_wide_data[mask]
    assert isinstance(masked_data, pd.DataFrame)
    assert masked_data.shape == simulate_wide_data.shape
    assert ~simulate_wide_data.isnull().any().any()
    assert masked_data.isnull().any().any()
    assert mask.index.name == simulate_wide_data.index.name
    assert mask.columns.name == simulate_wide_data.columns.name


def test_flatten_dataframe(simulate_wide_data):
    out = flatten_dataframe(simulate_wide_data)
    assert isinstance(out, np.ndarray)
    assert len(out) == simulate_wide_data.shape[0] * simulate_wide_data.shape[1]
    assert all([len(elem) == 3 for elem in out])


def test_unflatten_dataframe(simulate_wide_data):
    out = flatten_dataframe(simulate_wide_data)
    new = unflatten_dataframe(out, like_dataframe=simulate_wide_data)
    assert new.equals(simulate_wide_data)


def test_split_train_test(simulate_wide_data):
    # Dense data
    for train, test in split_train_test(simulate_wide_data, n_folds=5):
        assert train.shape == simulate_wide_data.shape
        assert test.shape == simulate_wide_data.shape
        # 1/5 of dense data should be sparse for training, i.e. 4/5 data folds
        assert train.notnull().sum().sum() == int(4 / 5 * simulate_wide_data.size)
        # 4/5 of dense data should be sparse for testing, i.e. 1/5 data folds
        assert test.notnull().sum().sum() == int(1 / 5 * simulate_wide_data.size)
        # Put them together and there should be no null values
        full = train.add(test, fill_value=0)
        assert not full.isnull().any().any()
        assert full.equals(simulate_wide_data)

    # Sparse data
    mask = create_sparse_mask(simulate_wide_data, n_mask_items=0.1)
    masked_data = simulate_wide_data[mask]
    masked_not_null = masked_data.notnull().sum().sum()

    for train, test in split_train_test(masked_data, n_folds=5):
        assert train.shape == mask.shape
        assert test.shape == mask.shape
        # Train and test should be more sparse than original
        assert train.isnull().sum().sum() > masked_data.isnull().sum().sum()
        assert test.isnull().sum().sum() > masked_data.isnull().sum().sum()

        # Put them together and sparsity should be n_mask_items above
        full = train.add(test, fill_value=0)
        # Also testing get_sparsity
        effective_sparsity = get_sparsity(full)
        assert np.allclose(effective_sparsity, 0.1)
        assert full.equals(masked_data)

        train_not_null = train.notnull().sum().sum()
        test_not_null = test.notnull().sum().sum()
        # And adhere close the expected train/test split
        assert np.allclose(train_not_null / masked_not_null, 0.8, atol=0.12)
        assert np.allclose(test_not_null / masked_not_null, 0.2, atol=0.12)

    # Numeric column names
    s = simulate_wide_data.copy()
    s.columns = range(s.shape[1])
    splits = split_train_test(s, n_folds=5)
    shapes = list(map(lambda s: (s[0].shape, s[1].shape), splits))
    assert all(
        list(
            map(
                lambda sp: sp[0] == sp[1] and sp[0] == s.shape and sp[1] == s.shape,
                shapes,
            )
        )
    )


def test_tune_hyperparameters(simulate_wide_data):
    """Grid search over .fit() arguments on dense (random masking) and sparse (cross-validation) data"""
    grid = {"user_fact_reg": [0, 0.1], "learning_rate": [0.001, 100]}
    fit_kwargs = {"n_factors": 5, "n_iterations": 30}

    # DENSE DATA
    out = tune_hyperparameters(
        NNMF_sgd,
        simulate_wide_data,
        grid,
        fit_kwargs=fit_kwargs,
        n_iter=3,
        random_state=0,
        verbose=True,
    )
    results = out["results"]
    assert out["nested_scores"] is None
    assert list(results.columns) == [*grid, "mean", "std", "failed"]
    assert results.shape[0] == 4
    # A learning rate of 100 diverges, so those combinations are flagged, ranked last, and never chosen
    assert out["best_params"]["learning_rate"] == 0.001
    assert set(out["best_params"]) == set(grid)
    assert (results.query("learning_rate == 100").failed == 3).all()
    assert results.query("learning_rate == 100")["mean"].isnull().all()
    assert results["mean"].iloc[:2].notnull().all()
    assert results["mean"].iloc[0] <= results["mean"].iloc[1]
    assert results.iloc[0][list(grid)].to_dict() == out["best_params"]

    # Same seed, same answer, with or without threads
    again = tune_hyperparameters(
        NNMF_sgd,
        simulate_wide_data,
        grid,
        fit_kwargs=fit_kwargs,
        n_iter=3,
        random_state=0,
        parallelize=True,
    )
    assert again["results"].equals(results)

    # Correlation is maximized rather than minimized
    corr = tune_hyperparameters(
        NNMF_sgd,
        simulate_wide_data,
        {"user_fact_reg": [0, 0.1]},
        metric="correlation",
        by_user=True,
        fit_kwargs=fit_kwargs,
        n_iter=2,
        random_state=0,
    )
    assert corr["results"]["mean"].iloc[0] >= corr["results"]["mean"].iloc[1]

    # SPARSE DATA with nested cross-validation
    masked_data = simulate_wide_data[create_sparse_mask(simulate_wide_data)]
    out = tune_hyperparameters(
        NNMF_sgd,
        masked_data,
        grid,
        fit_kwargs=fit_kwargs,
        n_folds=3,
        nested=True,
        n_inner_folds=2,
        random_state=0,
    )
    nested = out["nested_scores"]
    assert nested.shape == (3, len(grid) + 1)
    assert list(nested.columns) == [*grid, "score"]
    assert (nested.learning_rate == 0.001).all()
    assert nested.score.notnull().all()

    # Works for models without an error_is_nan attribute, and with a single value instead of a list
    out = tune_hyperparameters(Mean, simulate_wide_data, {"axis": 0}, n_iter=2)
    assert out["best_params"] == {"axis": 0}

    # Validation
    with pytest.raises(ValueError, match="metric"):
        tune_hyperparameters(NNMF_sgd, simulate_wide_data, grid, metric="r2")
    with pytest.raises(ValueError, match="param_grid"):
        tune_hyperparameters(NNMF_sgd, simulate_wide_data, {})
    with pytest.raises(ValueError, match="at least one value"):
        tune_hyperparameters(NNMF_sgd, simulate_wide_data, {"user_fact_reg": []})
    with pytest.raises(ValueError, match="both param_grid and fit_kwargs"):
        tune_hyperparameters(
            NNMF_sgd, simulate_wide_data, grid, fit_kwargs={"learning_rate": 0.1}
        )
    with pytest.raises(ValueError, match="failed to fit"):
        tune_hyperparameters(
            NNMF_sgd,
            simulate_wide_data,
            {"learning_rate": [100]},
            fit_kwargs=fit_kwargs,
            n_iter=2,
        )
