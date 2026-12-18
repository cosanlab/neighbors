"""
Modular testing for core algorithms. For ease of testing each test makes use of parameterized fixtures defined in conftest.py. Fixtures are passed in as args to each test function which automatically generates a complete grid of parameter combinations for each test.

Tests are split up by model for ease of modular testing (i.e. using pytest -k 'test_name') and to avoid creating uneccesary parameter combinations, thereby reducing the total number of tests.

For running tests in parallel `pip install pytest-xdist` and for nicer testing output `pip install pytest-sugar`.

Then you can run pytest locally using `pytest -rs -n auto`, to see skip messages at the end of the test session and visually confirm that only intended skipped tests are being skipped. To aid in this, all pytest.skip() messages end with 'OK' for intentionally skipped tests.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from neighbors import (
    BPMF,
    BPTF,
    KNN,
    Base,
    Mean,
    NNMF_mult,
    NNMF_sgd,
    create_sparse_mask,
)


def verify_fit(fit_kwargs):
    """Helper function to test fit call"""
    model = fit_kwargs.pop("model")
    # n_mask_items is a fixture that configures the model itself, not an argument to .fit()
    fit_kwargs.pop("n_mask_items", None)
    model.fit(**fit_kwargs)
    assert model.is_fit
    assert model.predictions is not None
    return model.summary(), model


def verify_results(results, model, true_scores=None):
    """Helper function to test results object"""
    assert isinstance(results, pd.DataFrame)
    assert model.overall_results is not None
    assert model.user_results is not None
    assert model.user_results.shape == (model.data.shape[0], 4 * 2)
    # 4 metrics, 2 datasets (default .summary returns observed and missing only), 2 "groups" (all, subject)
    assert results.shape == (4 * 2 * 2, 5)
    if model.is_dense:
        assert not results.isnull().any().any()
    else:
        assert results.isnull().sum().sum() == 8

    # For regression testing our results should be relatively consistent, this just ensures that. We expect performances to be in the same ballpark (+/- 2), so ignore MSE because that fluctuates much more than RMSE, MAE, or corr
    if true_scores is not None:
        assert np.allclose(
            results.query("metric != 'mse' and group == 'all'").score.to_numpy(),
            true_scores,
            atol=2,
        )


def verify_transform(model):
    out = model.transform()
    # Handle edge case where masking leads to an entire column of NaNs i.e. no ratings at all for a single item
    if not len(
        model.masked_data.columns[model.masked_data.isnull().all()].tolist()
    ) and not len(model.predictions.columns[model.predictions.isnull().all()].tolist()):
        # Aside from that edge case there should be no missing values in the output of .transform()
        assert not out.isnull().any().any()
    else:
        pytest.skip("Skip masking edgecase - OK")

    out = model.transform(return_only_predictions=True)
    assert out.equals(model.predictions)


def verify_plotting(model):
    for dataset in ["full", "observed", "missing"]:
        out = model.plot_predictions(dataset=dataset)
        if dataset != "missing":
            assert isinstance(out, tuple)
        plt.close("all")


def test_downsample(simulate_wide_data):
    n_users, n_items = simulate_wide_data.shape
    cf = Base(simulate_wide_data)
    assert cf.data.shape == (n_users, n_items)

    # Test sampling_freq has no effect if target_type = 'samples'
    sampling_freq, target = 10, 2
    expected_items = int(n_items * (1 / target))
    cf.downsample(sampling_freq=sampling_freq, n_samples=target, target_type="samples")
    assert cf.data.shape == (n_users, expected_items)

    # Test each target_type
    sampling_freq, target = 10, 2
    cf = Base(simulate_wide_data)
    expected_items = int(n_items * (1 / (target * sampling_freq)))
    cf.downsample(sampling_freq=sampling_freq, n_samples=target, target_type="seconds")
    assert cf.data.shape == (n_users, expected_items)

    sampling_freq, target = 10, 5
    cf = Base(simulate_wide_data)
    expected_items = int(n_items * (1 / (sampling_freq / target)))
    cf.downsample(sampling_freq=sampling_freq, n_samples=target, target_type="hz")
    assert cf.data.shape == (n_users, expected_items)

    # Make sure downsampling affects fitted model artifacts
    cf = Mean(simulate_wide_data, random_state=2)
    cf.create_masked_data(n_mask_items=0.5)
    cf.fit()
    cf.downsample(sampling_freq=sampling_freq, n_samples=target, target_type="hz")
    assert cf.data.shape == (n_users, expected_items)
    assert cf.mask.shape == (n_users, expected_items)
    assert cf.masked_data.shape == (n_users, expected_items)
    assert cf.predictions.shape == (n_users, expected_items)

    # Make sure downsampling affects fitted model artifactsa including dilation
    cf = Mean(simulate_wide_data, random_state=2)
    cf.create_masked_data(n_mask_items=0.5)
    cf.fit(dilate_by_nsamples=5)
    cf.downsample(sampling_freq=sampling_freq, n_samples=target, target_type="hz")
    assert cf.data.shape == (n_users, expected_items)
    assert cf.mask.shape == (n_users, expected_items)
    assert cf.dilated_mask.shape == (n_users, expected_items)
    assert cf.masked_data.shape == (n_users, expected_items)
    assert cf.predictions.shape == (n_users, expected_items)


def test_init_and_dilate(init, mask, n_mask_items):
    """Test model initialization, initial masking, and dilation"""

    print(init.__class__.__name__)
    # Test that we calculate a mask
    if mask is not None or n_mask_items is not None:
        assert init.is_masked
        assert init.masked_data.isnull().any().any()

    # Test the mask is the right shape
    if n_mask_items is not None:
        total_items = init.data.shape[1]
        if isinstance(n_mask_items, (float, np.floating)):
            n_false_items = int(total_items * n_mask_items)
        else:
            n_false_items = n_mask_items
        calculated_n_false_items = init.masked_data.isnull().sum(1).iloc[0]
        assert n_false_items == calculated_n_false_items

    # Test no accidental masking
    if mask is None and n_mask_items is None:
        assert not init.is_masked
        assert not init.masked_data.isnull().any().any()

        # Test fit failure when not masked
        with pytest.raises(ValueError):
            init.fit()
    if mask is not None or n_mask_items is not None:
        # Test dilation
        n_masked = init.masked_data.isnull().sum().sum()
        init.dilate_mask(n_samples=5)
        assert init.dilated_mask is not None
        assert init.is_mask_dilated is True
        # More values when we dilate the mask
        assert init.dilated_mask.sum().sum() > init.mask.sum().sum()
        # Fewer masked values after we dilate the mask
        assert n_masked > init.masked_data.isnull().sum().sum()


def test_dilation_centers_odd_width_kernel_on_observation():
    ratings = pd.Series(
        [np.nan, np.nan, np.nan, np.nan, 50, np.nan, np.nan, np.nan, np.nan]
    )

    dilated = Base._conv_ts_mean_overlap(ratings, n_samples=5)

    expected = np.array([np.nan, np.nan, 50, 50, 50, 50, 50, np.nan, np.nan])
    np.testing.assert_equal(dilated, expected)


def test_dilation_uses_documented_half_sample_alignment_for_even_width_kernel():
    ratings = pd.Series(
        [np.nan, np.nan, np.nan, np.nan, 50, np.nan, np.nan, np.nan, np.nan]
    )

    dilated = Base._conv_ts_mean_overlap(ratings, n_samples=4)

    expected = np.array([np.nan, np.nan, np.nan, 50, 50, 50, 50, np.nan, np.nan])
    np.testing.assert_equal(dilated, expected)


def test_dilation_averages_overlapping_centered_kernels():
    ratings = pd.Series(
        [np.nan, np.nan, np.nan, 20, np.nan, 80, np.nan, np.nan, np.nan]
    )

    dilated = Base._conv_ts_mean_overlap(ratings, n_samples=5)

    expected = np.array([np.nan, 20, 20, 50, 50, 50, 80, 80, np.nan])
    np.testing.assert_equal(dilated, expected)


def test_dilation_does_not_mutate_input_ratings():
    ratings = pd.Series([np.nan, 25, np.nan])
    original = ratings.copy()

    Base._conv_ts_mean_overlap(ratings, n_samples=3)

    pd.testing.assert_series_equal(ratings, original)


def test_mean(model, dilate_by_nsamples, n_mask_items):
    """Test Mean model"""
    if not isinstance(model, Mean):
        pytest.skip("Skip non Mean - OK")
    results, model = verify_fit(locals())
    if model.n_mask_items == 0.5 and not model.is_mask_dilated:
        true_scores = np.array(
            [
                0.55695942,
                19.73822567,
                25.1216878,
                0.61205836,
                18.62724324,
                23.57214148,
            ]
        )
    else:
        true_scores = None
    verify_results(results, model, true_scores)
    verify_plotting(model)
    verify_transform(model)


def test_knn(model, dilate_by_nsamples, n_mask_items, k, metric):
    """Test KNN model"""
    if not isinstance(model, KNN):
        pytest.skip("Skip non KNN - OK")
    results, model = verify_fit(locals())
    if (
        model.n_mask_items == 0.5
        and metric == "correlation"
        and not model.is_mask_dilated
        and k == 3
    ):
        true_scores = np.array(
            [
                0.84244861,
                14.40186486,
                17.49846264,
                0.86440771,
                13.20914251,
                15.95942564,
            ]
        )
    else:
        true_scores = None
    verify_results(results, model, true_scores)
    verify_plotting(model)
    verify_transform(model)


def test_knn_integer_ratings_with_fully_observed_item():
    """With integer ratings, an item that every user rated keeps an integer column after masking. Predictions for it are floats and should not raise"""
    rng = np.random.RandomState(0)
    data = pd.DataFrame(rng.randint(0, 100, size=(20, 10)))
    mask = create_sparse_mask(data, 0.3, random_state=0)
    mask.iloc[:, 0] = True
    model = KNN(data, mask=mask, verbose=False)
    model.fit()
    assert model.predictions.notnull().all().all()
    assert all(dtype.kind == "f" for dtype in model.predictions.dtypes)


def test_nmf_mult(model, dilate_by_nsamples, n_mask_items, n_factors, n_iterations):
    """Test NNMF_mult model"""
    if not isinstance(model, NNMF_mult):
        pytest.skip("Skip non NNMF_mult - OK")
    results, model = verify_fit(locals())
    if (
        model.n_mask_items == 0.5
        and not model.is_mask_dilated
        and n_iterations == 100
        and n_factors is None
    ):
        true_scores = np.array(
            [
                0.6645,
                18.7424,
                24.1340,
                0.9973,
                1.6227,
                2.3367,
            ]
        )
    else:
        true_scores = None
    verify_results(results, model, true_scores)
    verify_plotting(model)
    verify_transform(model)
    # Smoke test for plotting learning curves
    model.plot_learning()
    plt.close("all")


def test_nmf_mult_ignores_missing_entries(simulate_wide_data):
    """Missing entries must not act as observed zeros during multiplicative updating. Before the update denominators were masked, held-out predictions were dragged toward zero (mean ~14 vs a true mean ~38 on this fixture)"""
    model = NNMF_mult(simulate_wide_data, n_mask_items=0.5, random_state=2)
    model.fit(n_iterations=500, n_factors=10)
    missing = ~model.mask.to_numpy()
    truth = simulate_wide_data.to_numpy()[missing]
    pred = model.predictions.to_numpy()[missing]
    # Held-out predictions should be centered near the held-out truth, not near zero
    assert np.isclose(pred.mean(), truth.mean(), rtol=0.25)
    heldout_rmse = np.sqrt(np.mean((truth - pred) ** 2))
    assert heldout_rmse < 30
    # Training error is computed over observed entries only and should be lower than held-out error
    assert model.score(metric="rmse", dataset="observed", by_user=False) < heldout_rmse


def test_nmf_mult_input_handling():
    """Inputs the multiplicative updates cannot handle are rejected, and other numeric types are accepted"""
    data = pd.DataFrame([[1.0, np.nan], [2.0, 3.0]])

    def fit(frame, **kwargs):
        model = NNMF_mult(frame, random_state=0, verbose=False)
        model.fit(n_factors=1, **kwargs)
        return model

    assert np.allclose(
        fit(data.astype(np.float32)).predictions, fit(data).predictions, atol=1e-4
    )
    with pytest.raises(ValueError, match="no observed ratings"):
        fit(pd.DataFrame([[np.nan]]))
    with pytest.raises(ValueError, match="n_iterations"):
        fit(data, n_iterations=0)
    with pytest.raises(ValueError, match="eps"):
        fit(data, eps=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        fit(pd.DataFrame([[-1.0, np.nan], [2.0, 3.0]]))


def test_nmf_mult_unrated_users_and_items():
    """Users and items with no training ratings get the average trained factors instead of factors of zero"""
    rng = np.random.RandomState(0)
    signal = np.abs(rng.normal(size=(12, 2))) @ np.abs(rng.normal(size=(2, 9)))
    data = pd.DataFrame(10 * signal + 5)
    mask = pd.DataFrame(rng.rand(12, 9) < 0.7)
    mask.iloc[3, :] = False
    mask.iloc[:, [2, 5]] = False
    rated_users = mask.any(axis=1).to_numpy()
    rated_items = mask.any(axis=0).to_numpy()

    model = NNMF_mult(data, mask=mask, random_state=0, verbose=False)
    model.fit(n_factors=3, n_iterations=200)
    assert np.allclose(model.W[3], model.W[rated_users].mean(axis=0))
    assert np.allclose(model.H[:, [2, 5]].T, model.H[:, rated_items].mean(axis=1))
    # Their predictions are no longer pinned to the lowest observed rating
    lowest = data[mask].min().min()
    assert model.predictions.iloc[3].min() > lowest
    assert model.predictions[[2, 5]].min().min() > lowest


def test_nmf_predictions_clipped_to_observed_range(simulate_wide_data):
    """By default NNMF predictions are clipped to the observed rating range, since unconstrained bias terms can otherwise push predictions outside it (issue #47)"""
    for cls in [NNMF_mult, NNMF_sgd]:
        clipped = cls(simulate_wide_data, n_mask_items=0.5, random_state=2)
        clipped.fit(n_iterations=50)
        unclipped = cls(simulate_wide_data, n_mask_items=0.5, random_state=2)
        unclipped.fit(n_iterations=50, clip_predictions=False)
        vmin = unclipped.masked_data.min().min()
        vmax = unclipped.masked_data.max().max()
        assert (clipped.predictions >= vmin).all().all()
        assert (clipped.predictions <= vmax).all().all()
        # Clipping should be the only difference between the two fits
        np.testing.assert_allclose(
            clipped.predictions.to_numpy(),
            unclipped.predictions.clip(vmin, vmax).to_numpy(),
        )


def test_nmf_clip_bounds_ignore_dilation(simulate_wide_data):
    """Clip bounds come from the raw observed ratings, not the dilated training data. Dilation replaces masked_data with a moving average whose range is narrower than the observed ratings, so clipping to it would truncate legitimate predictions"""
    for cls in [NNMF_mult, NNMF_sgd]:
        clipped = cls(simulate_wide_data, n_mask_items=0.5, random_state=2)
        clipped.fit(n_iterations=50, dilate_by_nsamples=5)
        observed = clipped.data[clipped.mask]
        vmin, vmax = observed.min().min(), observed.max().max()
        # Premise: dilation shrinks the range of masked_data
        assert clipped.masked_data.min().min() > vmin
        assert clipped.masked_data.max().max() < vmax
        # Predictions are bounded by the observed range...
        assert (clipped.predictions >= vmin).all().all()
        assert (clipped.predictions <= vmax).all().all()
        # ...and not by the narrower dilated range
        unclipped = cls(simulate_wide_data, n_mask_items=0.5, random_state=2)
        unclipped.fit(n_iterations=50, dilate_by_nsamples=5, clip_predictions=False)
        np.testing.assert_allclose(
            clipped.predictions.to_numpy(),
            unclipped.predictions.clip(vmin, vmax).to_numpy(),
        )


def test_nmf_clip_range(simulate_wide_data):
    """An explicit clip_range overrides the observed min/max, and is validated"""
    for cls in [NNMF_mult, NNMF_sgd]:
        unclipped = cls(simulate_wide_data, n_mask_items=0.5, random_state=2)
        unclipped.fit(n_iterations=50, clip_predictions=False)
        # Pick a range strictly inside the observed range so clipping is guaranteed to bite
        lo, hi = 20.0, 100.0
        assert unclipped.predictions.min().min() < lo
        assert unclipped.predictions.max().max() > hi

        clipped = cls(simulate_wide_data, n_mask_items=0.5, random_state=2)
        clipped.fit(n_iterations=50, clip_range=(lo, hi))
        assert clipped.clip_range == (lo, hi)
        assert (clipped.predictions >= lo).all().all()
        assert (clipped.predictions <= hi).all().all()
        np.testing.assert_allclose(
            clipped.predictions.to_numpy(),
            unclipped.predictions.clip(lo, hi).to_numpy(),
        )
        # Default is the observed range
        assert unclipped.clip_range is None

        # Validation
        model = cls(simulate_wide_data, n_mask_items=0.5, random_state=2)
        with pytest.raises(ValueError, match="clip_predictions=False"):
            model.fit(n_iterations=5, clip_predictions=False, clip_range=(lo, hi))
        with pytest.raises(TypeError, match="tuple"):
            model.fit(n_iterations=5, clip_range=5)
        with pytest.raises(ValueError, match="min < max"):
            model.fit(n_iterations=5, clip_range=(hi, lo))
        with pytest.raises(ValueError, match="min < max"):
            model.fit(n_iterations=5, clip_range=(lo, np.nan))


def test_nmf_sgd_nan_divergence(simulate_wide_data):
    """A degenerate learning rate should make SGD diverge to NaN errors, which are caught and flagged rather than silently propagated or raised"""
    model = NNMF_sgd(simulate_wide_data, n_mask_items=0.5, random_state=2)
    model.fit(n_iterations=100, learning_rate=100)
    assert model.error_is_nan is True
    assert model.converged is False
    # Only iterations that completed are kept in the error history
    assert len(model.error_history) == model._n_iter
    assert np.isfinite(model.error_history).all()


def test_nmf_sgd_late_divergence():
    """Factors that overflow on the final update, after the last error was checked, should still be flagged"""
    # One user, two ratings, one pass. The second rating is so much larger than the first that its update overflows, and there is no later rating whose error would reveal it
    data = pd.DataFrame([[1e150, 1e300, np.nan]])
    model = NNMF_sgd(data, random_state=0, verbose=False)
    model.fit(learning_rate=1.0, n_iterations=1, n_factors=1, use_bias=False)
    assert not np.isfinite(model.item_vecs).all()
    assert model.error_is_nan is True
    assert model.converged is False


def test_nmf_sgd_fit_validation(simulate_wide_data):
    """Arguments that would leave the model untrained are rejected"""
    model = NNMF_sgd(simulate_wide_data, n_mask_items=0.5, random_state=2)
    with pytest.raises(ValueError, match="n_iterations"):
        model.fit(n_iterations=0)
    for bad in [0, -1, 2.0, True]:
        with pytest.raises(TypeError, match="n_factors"):
            model.fit(n_factors=bad)
    for bad in [0, 1.5]:
        with pytest.raises(ValueError, match="patience"):
            model.fit(patience=bad)
    for bad in [0, 1, -0.1]:
        with pytest.raises(ValueError, match="validation_fraction"):
            model.fit(validation_fraction=bad)


@pytest.mark.parametrize("algorithm", [NNMF_mult, NNMF_sgd, BPMF])
def test_n_factors_limited_by_smaller_dimension(algorithm):
    """More factors than the smaller of the number of users and items is rejected, whichever dimension is smaller"""
    rng = np.random.RandomState(0)
    wide = pd.DataFrame(rng.rand(6, 15) * 10)
    for data in [wide, wide.T]:
        model = algorithm(data, n_mask_items=0.3, random_state=0, verbose=False)
        with pytest.raises(TypeError, match="n_factors"):
            model.fit(n_factors=7)
        model.fit(n_factors=6)
        assert model.n_factors == 6


@pytest.mark.parametrize("algorithm", [Mean, KNN, NNMF_mult, NNMF_sgd, BPMF])
def test_fit_warns_about_unused_arguments(algorithm, simulate_wide_data):
    """A misspelled or unsupported fit argument is reported instead of silently ignored"""
    model = algorithm(simulate_wide_data, n_mask_items=0.5, random_state=0)
    with pytest.warns(UserWarning, match="max_iterations"):
        model.fit(max_iterations=10)
    # Nothing is reported when every argument is used
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model.fit()


def test_nmf_sgd_update_rule():
    """One update moves both factors using the values from before the update, and the global bias is the mean of the observed ratings"""
    # Item 0 has one rating and item 1 has three, so the mean of item means (2.5) differs from the mean of ratings (3.25)
    data = pd.DataFrame([[1.0, 4.0], [np.nan, 4.0], [np.nan, 4.0]])
    model = NNMF_sgd(data, random_state=0, verbose=False)
    model.fit(n_factors=1, n_iterations=1)
    assert np.isclose(model.global_bias, 3.25)

    # A single rating, no biases: starting from user factor p and item factor q the error is e = r - p * q, and both factors move by learning_rate * e times the *other's starting value*
    single = pd.DataFrame([[2.0, np.nan]])
    lr = 0.1
    init = np.random.RandomState(0)
    p = np.abs(init.normal(scale=1.0, size=(1, 1)))[0, 0]
    q = np.abs(init.normal(scale=1.0, size=(1, 2)))[0, 0]
    model = NNMF_sgd(single, random_state=0, verbose=False)
    model.fit(n_factors=1, n_iterations=1, learning_rate=lr, use_bias=False)
    e = 2.0 - p * q
    assert np.isclose(model.user_vecs[0, 0], p + lr * e * q)
    assert np.isclose(model.item_vecs[0, 0], q + lr * e * p)


def test_nmf_sgd_nonnegative_factors(simulate_wide_data):
    """Factors are never negative, including without the end-of-pass clipping older versions relied on"""
    model = NNMF_sgd(simulate_wide_data, n_mask_items=0.5, random_state=2)
    for n_iterations in [1, 7]:
        model.fit(n_factors=10, n_iterations=n_iterations)
        assert model.user_vecs.min() >= 0 and model.item_vecs.min() >= 0


def test_nmf_training_range_excludes_held_out():
    """Held-out ratings must not influence the fit, including through the normalization of the training error"""
    rng = np.random.RandomState(0)
    data = pd.DataFrame(rng.rand(20, 30) * 10)
    mask = pd.DataFrame(rng.rand(20, 30) < 0.6)
    extreme = data.copy()
    extreme.iloc[~mask.to_numpy()] = 1e7
    for cls in [NNMF_mult, NNMF_sgd]:
        a = cls(data, mask=mask, random_state=0, verbose=False)
        a.fit(n_factors=5, n_iterations=200)
        b = cls(extreme, mask=mask, random_state=0, verbose=False)
        b.fit(n_factors=5, n_iterations=200)
        assert a._n_iter == b._n_iter
        assert a.predictions.equals(b.predictions)


def test_smooth_time_second_order():
    """Second-order smoothing penalizes curvature, so it leaves straight lines alone where first-order smoothing flattens them"""
    from neighbors._fit import smooth_time

    rng = np.random.RandomState(0)
    strength = 2.5
    for n_times in [3, 4, 40]:
        old = rng.normal(size=(n_times, 3))
        new = old.copy()
        smooth_time(new, strength, 2)
        diffs = np.diff(np.eye(n_times), n=2, axis=0)
        assert np.allclose((np.eye(n_times) + strength * diffs.T @ diffs) @ new, old)

    line = np.linspace(0, 5, 40)[:, np.newaxis] * np.array([[1.0, -2.0]])
    kept = line.copy()
    smooth_time(kept, 100.0, 2)
    assert np.allclose(kept, line)
    flattened = line.copy()
    smooth_time(flattened, 100.0, 1)
    assert (np.ptp(flattened, axis=0) < 0.75 * np.ptp(line, axis=0)).all()

    # Too few time-points to take a second difference
    pair = line[:2].copy()
    smooth_time(pair, strength, 2)
    assert np.array_equal(pair, line[:2])


def test_smooth_time():
    """The smoothing step solves (I + strength * L) new = old, keeps non-negative values non-negative and preserves each column's mean"""
    from neighbors._fit import smooth_time

    rng = np.random.RandomState(0)
    n_times, strength = 40, 2.5
    old = np.abs(rng.normal(size=(n_times, 3)))
    new = old.copy()
    smooth_time(new, strength)
    diffs = np.diff(np.eye(n_times), axis=0)
    assert np.allclose((np.eye(n_times) + strength * diffs.T @ diffs) @ new, old)
    assert new.min() >= 0
    assert np.allclose(new.mean(axis=0), old.mean(axis=0))
    assert np.abs(np.diff(new, axis=0)).sum() < np.abs(np.diff(old, axis=0)).sum()
    # No smoothing leaves values alone, and a single time-point has nothing to smooth toward
    unchanged = old.copy()
    smooth_time(unchanged, 0.0)
    assert np.allclose(unchanged, old)
    single = old[:1].copy()
    smooth_time(single, strength)
    assert np.array_equal(single, old[:1])


def test_nmf_sgd_temporal_reg():
    """A temporal penalty should improve held-out predictions of smooth, sparsely sampled time-series, and fill in time-points nobody rated"""
    rng = np.random.RandomState(0)
    n_users, n_times = 15, 200
    time = np.linspace(0, 4 * np.pi, n_times)
    courses = np.stack([np.sin(time) + 1, np.cos(time / 2) + 1, time / time.max()])
    signal = np.abs(rng.normal(size=(n_users, 3))) @ courses
    data = pd.DataFrame(100 * signal / signal.max() + rng.normal(size=signal.shape))
    mask = pd.DataFrame(rng.rand(n_users, n_times) < 0.1)
    unrated = ~mask.any(axis=0).to_numpy()
    assert unrated.any()

    scores, models = {}, {}
    for temporal_reg in [0.0, 1000.0]:
        for use_bias in [True, False]:
            model = NNMF_sgd(data, mask=mask, random_state=0, verbose=False)
            model.fit(
                n_factors=5,
                n_iterations=300,
                tol=0,
                temporal_reg=temporal_reg,
                use_bias=use_bias,
            )
            assert model.error_is_nan is False
            assert model.user_vecs.min() >= 0 and model.item_vecs.min() >= 0
            scores[temporal_reg, use_bias] = model.score(by_user=False)
            models[temporal_reg, use_bias] = model
    for use_bias in [True, False]:
        assert scores[1000.0, use_bias] < 0.75 * scores[0.0, use_bias]

    # Without the penalty the per-rating updates never reach unrated time-points, so they all share the average factors; with it they are interpolated from their neighbours and differ from one another
    plain, smooth = models[0.0, False], models[1000.0, False]
    assert np.allclose(np.ptp(plain.item_vecs[:, unrated], axis=1), 0)
    assert np.ptp(smooth.item_vecs[:, unrated], axis=1).max() > 1
    jumps = np.abs(np.diff(smooth.predictions.to_numpy(), axis=1)).mean()
    assert jumps < np.abs(np.diff(plain.predictions.to_numpy(), axis=1)).mean()

    # Penalizing curvature instead also helps, and the factors stay non-negative even though that smoothing can overshoot
    second = NNMF_sgd(data, mask=mask, random_state=0, verbose=False)
    second.fit(
        n_factors=5, n_iterations=300, tol=0, temporal_reg=1000.0, temporal_order=2
    )
    assert second.temporal_order == 2
    assert second.error_is_nan is False
    assert second.user_vecs.min() >= 0 and second.item_vecs.min() >= 0
    assert second.score(by_user=False) < 0.75 * scores[0.0, True]
    assert not second.predictions.equals(models[1000.0, True].predictions)
    for bad in [0, 3, 1.5]:
        with pytest.raises(ValueError, match="temporal_order"):
            model.fit(temporal_order=bad)

    # Default is no penalty
    model = NNMF_sgd(data, mask=mask, random_state=0, verbose=False)
    model.fit(n_factors=5, n_iterations=5)
    assert model.temporal_reg == 0
    for bad in [-1.0, np.nan, np.inf]:
        with pytest.raises(ValueError, match="temporal_reg"):
            model.fit(temporal_reg=bad)


def test_nmf_sgd_convergence_statistic(simulate_wide_data):
    """The tracked error is the training error of the model as it stands after each pass, and training stops once it has stopped changing for `patience` passes in a row"""
    model = NNMF_sgd(simulate_wide_data, n_mask_items=0.5, random_state=2)
    model.fit(n_factors=5, n_iterations=40, tol=0, clip_predictions=False)
    train = model.masked_data.to_numpy()
    observed = ~np.isnan(train)
    rmse = np.sqrt(np.mean((model.predictions.to_numpy() - train)[observed] ** 2))
    data_range = train[observed].max() - train[observed].min()
    assert len(model.error_history) == 40
    assert np.isclose(model.error_history[-1], rmse / data_range)
    assert np.isclose(model._norm_rmse, rmse / data_range)
    assert model.converged is False

    # A tolerance every pass meets stops training after exactly `patience` passes
    for patience in [1, 3, 7]:
        model.fit(n_factors=5, n_iterations=40, tol=np.inf, patience=patience)
        assert model.converged is True
        assert len(model.error_history) == patience


def test_nmf_sgd_early_stopping():
    """Holding out some training ratings finds the pass at which held-out error is lowest, which stops an over-parameterized model from fitting noise"""
    rng = np.random.RandomState(0)
    n_users, n_items = 40, 60
    signal = np.abs(rng.normal(size=(n_users, 2))) @ np.abs(
        rng.normal(size=(2, n_items))
    )
    data = pd.DataFrame(signal + rng.normal(scale=0.5, size=signal.shape))
    mask = pd.DataFrame(rng.rand(n_users, n_items) < 0.3)
    fit_kwargs = dict(n_factors=30, n_iterations=2000, learning_rate=0.01)

    plain = NNMF_sgd(data, mask=mask, random_state=0, verbose=False)
    plain.fit(**fit_kwargs)
    assert plain.validation_history is None and plain.best_iteration is None

    model = NNMF_sgd(data, mask=mask, random_state=0, verbose=False)
    model.fit(validation_fraction=0.2, patience=10, **fit_kwargs)
    assert model.error_is_nan is False and model.converged is True
    # Tracking stopped once held-out error had been more than 2% above its lowest for `patience` passes in a row
    history = model.validation_history
    worse = history > history.min() * 1.02
    assert len(history) < 2000
    assert worse[-10:].all() and not worse[-11]
    # `best_iteration` is the last pass at which held-out error was still within 2% of its lowest
    assert model.best_iteration == np.flatnonzero(~worse)[-1] + 1
    assert np.argmin(history) + 1 <= model.best_iteration < len(history)
    # The final model was trained on all of the training ratings for that many passes
    assert len(model.error_history) == model.best_iteration
    assert model.score(by_user=False) < plain.score(by_user=False)

    # Same seed, same fit; and the held-out ratings never include ratings hidden by the mask
    again = NNMF_sgd(data, mask=mask, random_state=0, verbose=False)
    again.fit(validation_fraction=0.2, patience=10, **fit_kwargs)
    assert again.predictions.equals(model.predictions)
    changed = data.copy()
    changed[~mask] = 1e6
    other = NNMF_sgd(changed, mask=mask, random_state=0, verbose=False)
    other.fit(validation_fraction=0.2, patience=10, **fit_kwargs)
    assert other.best_iteration == model.best_iteration
    assert np.allclose(other.user_vecs, model.user_vecs)

    # Held-out error that never gets worse does not stop training: here it is flat to within rounding once the fit has converged, and the refit then trains for as long as the first stage did
    exact = pd.DataFrame(signal)
    flat = NNMF_sgd(exact, mask=mask, random_state=0, verbose=False)
    flat.fit(
        n_factors=2,
        n_iterations=300,
        learning_rate=0.01,
        validation_fraction=0.2,
        tol=0,
    )
    assert len(flat.validation_history) == 300
    assert flat.best_iteration > 150

    # Works together with dilation and the temporal penalty
    for extra in [{"dilate_by_nsamples": 3}, {"temporal_reg": 10.0}]:
        combo = NNMF_sgd(data, mask=mask, random_state=0, verbose=False)
        combo.fit(validation_fraction=0.2, **fit_kwargs, **extra)
        assert combo.error_is_nan is False
        assert combo.best_iteration >= 1

    # A diverging fit is still reported as one
    bad = NNMF_sgd(data * 1e3, mask=mask, random_state=0, verbose=False)
    bad.fit(n_factors=30, n_iterations=50, learning_rate=1.0, validation_fraction=0.2)
    assert bad.error_is_nan is True and bad.converged is False


def test_nmf_sgd_unrated_users_and_items():
    """Users and items with no training ratings are given the average trained factors instead of keeping their random starting values"""
    rng = np.random.RandomState(0)
    signal = np.abs(rng.normal(size=(12, 2))) @ np.abs(rng.normal(size=(2, 9)))
    data = pd.DataFrame(10 * signal)
    mask = pd.DataFrame(rng.rand(12, 9) < 0.7)
    mask.iloc[3, :] = False
    mask.iloc[:, [2, 5]] = False
    rated_users = mask.any(axis=1).to_numpy()
    rated_items = mask.any(axis=0).to_numpy()
    assert rated_users.sum() == 11 and rated_items.sum() == 7

    for use_bias in [True, False]:
        model = NNMF_sgd(data, mask=mask, random_state=0, verbose=False)
        model.fit(n_factors=3, n_iterations=200, use_bias=use_bias)
        assert np.allclose(
            model.user_vecs[3], model.user_vecs[rated_users].mean(axis=0)
        )
        for item in [2, 5]:
            assert np.allclose(
                model.item_vecs[:, item], model.item_vecs[:, rated_items].mean(axis=1)
            )
        assert model.user_bias[3] == 0 and not model.item_bias[[2, 5]].any()
    # Without biases the unrated user is predicted from the factors alone, so those predictions are not all near zero
    assert model.predictions.iloc[3].min() > 1


def test_nmf_sgd_mask_label_order():
    """A mask whose rows are in a different order to the data's is aligned by label, like every other model"""
    rng = np.random.RandomState(1)
    data = pd.DataFrame(rng.rand(6, 5) * 10)
    mask = pd.DataFrame(rng.rand(6, 5) < 0.6)
    a = NNMF_sgd(data, mask=mask, random_state=0, verbose=False)
    a.fit(n_factors=2, n_iterations=50)
    b = NNMF_sgd(data, mask=mask.iloc[::-1], random_state=0, verbose=False)
    b.fit(n_factors=2, n_iterations=50)
    assert b.error_is_nan is False
    assert a.predictions.equals(b.predictions)


def test_nmf_sgd_no_bias(simulate_wide_data):
    """Without biases predictions come from the non-negative factors alone"""
    model = NNMF_sgd(simulate_wide_data, n_mask_items=0.5, random_state=2)
    model.fit(n_factors=10, n_iterations=100, use_bias=False, clip_predictions=False)
    assert model.use_bias is False
    assert model.global_bias == 0
    assert not model.user_bias.any()
    assert not model.item_bias.any()
    assert model.user_vecs.min() >= 0 and model.item_vecs.min() >= 0
    assert np.allclose(model.predictions.to_numpy(), model.user_vecs @ model.item_vecs)
    assert model.predictions.min().min() >= 0
    # Bias regularization has nothing to act on
    other = NNMF_sgd(simulate_wide_data, n_mask_items=0.5, random_state=2)
    other.fit(
        n_factors=10,
        n_iterations=100,
        use_bias=False,
        clip_predictions=False,
        user_bias_reg=0.5,
        item_bias_reg=0.5,
    )
    assert other.predictions.equals(model.predictions)

    # Biases are used by default and change the fit
    biased = NNMF_sgd(simulate_wide_data, n_mask_items=0.5, random_state=2)
    biased.fit(n_factors=10, n_iterations=100, clip_predictions=False)
    assert biased.use_bias is True
    assert biased.global_bias != 0
    assert biased.user_bias.any() and biased.item_bias.any()
    assert not biased.predictions.equals(model.predictions)


def test_nmf_sgd(model, dilate_by_nsamples, n_mask_items, n_factors, n_iterations):
    """Test NNMF_sgd model"""
    if not isinstance(model, NNMF_sgd):
        pytest.skip("Skip non NNMF_sgd - OK")
    results, model = verify_fit(locals())
    if (
        model.n_mask_items == 0.5
        and not model.is_mask_dilated
        and n_iterations == 100
        and n_factors is None
        and model.converged is True
    ):
        true_scores = np.array(
            [
                0.78658875,
                15.44602272,
                18.85269805,
                0.99977349,
                0.49171737,
                0.63997854,
            ]
        )
    else:
        true_scores = None
    verify_results(results, model, true_scores)
    verify_plotting(model)
    verify_transform(model)
    # Smoke test for plotting learning curves
    model.plot_learning()
    plt.close("all")


def simulate_low_rank(n_users=60, n_items=80, rank=3, noise_std=1.0, seed=0):
    """Low-rank ratings plus Gaussian noise, so the true noise level is known"""
    rng = np.random.RandomState(seed)
    signal = rng.normal(size=(n_users, rank)) @ rng.normal(size=(rank, n_items))
    signal = 50 + 10 * signal
    data = pd.DataFrame(signal + rng.normal(scale=noise_std, size=signal.shape))
    data.index.name, data.columns.name = "User", "Item"
    return data, signal


def test_bpmf(model, dilate_by_nsamples, n_mask_items, n_factors):
    """Test BPMF model"""
    if not isinstance(model, BPMF):
        pytest.skip("Skip non BPMF - OK")
    model.fit(
        n_factors=n_factors,
        n_samples=20,
        burn_in=10,
        dilate_by_nsamples=dilate_by_nsamples,
    )
    assert model.is_fit
    assert model.n_factors == (50 if n_factors is None else n_factors)
    assert model.user_vecs.shape == (model.n_users, model.n_factors)
    assert model.item_vecs.shape == (model.n_factors, model.n_items)
    assert len(model.error_history) == 30
    verify_results(model.summary(), model)
    verify_plotting(model)
    verify_transform(model)
    model.plot_learning()
    model.plot_factors()
    plt.close("all")

    # Uncertainty estimates
    for std in [model.posterior_std, model.predictive_std]:
        assert std.shape == model.data.shape
        assert (std > 0).all().all()
    assert (model.predictive_std >= model.posterior_std).all().all()
    lower, upper = model.prediction_interval()
    assert (lower <= model.predictions).all().all()
    assert (upper >= model.predictions).all().all()
    narrow_lower, narrow_upper = model.prediction_interval(level=0.5, kind="posterior")
    assert ((narrow_upper - narrow_lower) <= (upper - lower)).all().all()
    with pytest.raises(ValueError, match="level"):
        model.prediction_interval(level=1.5)
    with pytest.raises(ValueError, match="kind"):
        model.prediction_interval(kind="credible")


def test_bpmf_reproducible(simulate_wide_data):
    """Unlike the NNMF models random_state controls the entire fit"""
    fits = []
    for _ in range(2):
        model = BPMF(simulate_wide_data, n_mask_items=0.5, random_state=2)
        model.fit(n_samples=20, burn_in=10)
        fits.append(model.predictions.to_numpy())
    np.testing.assert_array_equal(fits[0], fits[1])


def test_bpmf_validates_fit_args(simulate_wide_data):
    model = BPMF(simulate_wide_data, n_mask_items=0.5, random_state=2)
    with pytest.raises(TypeError, match="n_factors"):
        model.fit(n_factors=0)
    with pytest.raises(TypeError, match="n_factors"):
        model.fit(n_factors=5.0)
    with pytest.raises(ValueError, match="n_samples"):
        model.fit(n_samples=0)
    with pytest.raises(ValueError, match="burn_in"):
        model.fit(burn_in=-1)
    with pytest.raises(ValueError, match="n_chains"):
        model.fit(n_chains=0)


def test_bpmf_pools_chains(simulate_wide_data):
    """Chains are seeded from random_state and pooled into one posterior: the mean of the chain means, with the spread between chains added to the variance"""
    from neighbors._fit import bpmf_gibbs

    model = BPMF(simulate_wide_data, n_mask_items=0.5, random_state=2, verbose=False)
    model.fit(n_factors=5, n_samples=20, burn_in=10, clip_predictions=False)
    assert model.n_chains == 4
    assert model.error_history.shape == (30, 4)
    assert model.noise_precision_history.shape == (30, 4)
    assert model.rhat.shape == model.data.shape
    assert (model.rhat.stack() > 0.9).all()

    # Re-run the four chains by hand from the same seeds
    seeds = np.random.RandomState(2)
    # Creating the mask draws from the random state first, so replay that before drawing the chain seeds
    BPMF(simulate_wide_data, n_mask_items=0.5, random_state=seeds, verbose=False)
    X = model.masked_data.to_numpy(dtype=float)
    M = np.isfinite(X)
    R = np.where(M, (X - model._center) / model._scale, 0.0)
    chains = [
        bpmf_gibbs(R, M.astype(float), 5, 20, 10, np.random.RandomState(seed))
        for seed in seeds.randint(np.iinfo(np.int32).max, size=4)
    ]
    means = np.stack([c["pred_mean"] for c in chains])
    within = np.mean([c["pred_var"] for c in chains], axis=0)
    np.testing.assert_allclose(
        model._pred_mean, means.mean(axis=0) * model._scale + model._center
    )
    np.testing.assert_allclose(
        model.posterior_std.to_numpy(),
        np.sqrt(within + means.var(axis=0)) * model._scale,
    )
    np.testing.assert_allclose(model.user_vecs, chains[0]["U"])

    single = BPMF(simulate_wide_data, mask=model.mask, random_state=2, verbose=False)
    single.fit(n_factors=5, n_samples=20, burn_in=10, n_chains=1)
    assert single.rhat is None
    assert single.error_history.shape == (30, 1)


def test_bpmf_recovers_known_structure():
    """On low-rank data with known Gaussian noise the model should recover the signal better than the item mean, estimate the noise level, and produce calibrated intervals"""
    noise_std = 5.0
    data, signal = simulate_low_rank(noise_std=noise_std)
    actual = data.to_numpy()

    def coverage(model, target, kind):
        lower, upper = model.prediction_interval(level=0.95, kind=kind)
        covered = (target >= lower.to_numpy()) & (target <= upper.to_numpy())
        return covered[~model.mask.to_numpy()].mean()

    # With the true number of factors both kinds of interval are calibrated
    model = BPMF(data, n_mask_items=0.5, random_state=1, verbose=False)
    model.fit(n_factors=3, clip_predictions=False)
    baseline = Mean(data, mask=model.mask, verbose=False)
    baseline.fit()
    assert model.score(by_user=False) < 0.5 * baseline.score(by_user=False)
    assert abs(model.noise_std - noise_std) / noise_std < 0.1
    assert 0.92 < coverage(model, actual, "predictive") < 0.98
    assert 0.92 < coverage(model, signal, "posterior") < 0.98

    # With more factors than the data have, the surplus factors absorb some noise. The predictive interval for a new rating stays calibrated, but noise is underestimated and the posterior interval for the noise-free rating becomes conservative
    surplus = BPMF(data, mask=model.mask, random_state=1, verbose=False)
    surplus.fit(n_factors=10, clip_predictions=False)
    assert surplus.score(by_user=False) < 0.5 * baseline.score(by_user=False)
    assert 0.92 < coverage(surplus, actual, "predictive") < 0.98
    assert surplus.noise_std < model.noise_std
    assert coverage(surplus, signal, "posterior") > 0.95


def test_bpmf_is_scale_invariant():
    """Ratings are standardized internally, so rescaling the data only rescales the predictions"""
    data, _ = simulate_low_rank(noise_std=5.0)
    small = BPMF(data, n_mask_items=0.5, random_state=3, verbose=False)
    small.fit(n_samples=30, burn_in=20, clip_predictions=False)
    big = BPMF(data * 100 - 7, mask=small.mask, random_state=3, verbose=False)
    # Same seed, but the mask draw consumed random numbers in `small` only, so realign the streams
    big.random_state = np.random.RandomState(3)
    small = BPMF(data, mask=small.mask, random_state=3, verbose=False)
    small.fit(n_samples=30, burn_in=20, clip_predictions=False)
    big.fit(n_samples=30, burn_in=20, clip_predictions=False)
    np.testing.assert_allclose(
        big.predictions.to_numpy(), small.predictions.to_numpy() * 100 - 7, rtol=1e-6
    )


def test_bpmf_clipping(simulate_wide_data):
    """BPMF shares the NNMF clipping behavior"""
    unclipped = BPMF(simulate_wide_data, n_mask_items=0.5, random_state=2)
    unclipped.fit(n_samples=20, burn_in=10, clip_predictions=False)
    lo, hi = 20.0, 100.0
    clipped = BPMF(simulate_wide_data, n_mask_items=0.5, random_state=2)
    clipped.fit(n_samples=20, burn_in=10, clip_range=(lo, hi))
    np.testing.assert_allclose(
        clipped.predictions.to_numpy(), unclipped.predictions.clip(lo, hi).to_numpy()
    )
    lower, upper = clipped.prediction_interval()
    assert (lower >= lo).all().all() and (upper <= hi).all().all()


def simulate_smooth_timeseries(n_users=30, n_times=200, rank=3, noise_std=3.0, seed=0):
    """Ratings over time built from a few smooth time courses that users weight differently, plus Gaussian noise"""
    rng = np.random.RandomState(seed)
    t = np.linspace(0, 1, n_times)
    courses = np.stack(
        [np.sin(2 * np.pi * (k + 1) * t + rng.uniform(0, np.pi)) for k in range(rank)]
    )
    signal = 50 + 15 * rng.normal(size=(n_users, rank)) @ courses
    data = pd.DataFrame(signal + rng.normal(scale=noise_std, size=signal.shape))
    data.index.name, data.columns.name = "User", "Item"
    return data


@pytest.mark.parametrize("order", [1, 2])
def test_bpmf_temporal_prior(order):
    """On smooth time-series the temporal prior should beat treating time-points as exchangeable, without dilation, and keep intervals calibrated"""
    data = simulate_smooth_timeseries()
    plain = BPMF(data, n_mask_items=0.9, random_state=0, verbose=False)
    plain.fit(n_factors=5, clip_predictions=False)
    temporal = BPMF(data, mask=plain.mask, random_state=0, verbose=False)
    temporal.fit(n_factors=5, temporal_order=order, clip_predictions=False)
    assert temporal.temporal_order == order
    assert not temporal.is_mask_dilated
    assert temporal.score(by_user=False) < 0.75 * plain.score(by_user=False)

    missing = ~temporal.mask.to_numpy()
    actual = data.to_numpy()
    lower, upper = temporal.prediction_interval(level=0.95)
    covered = (actual >= lower.to_numpy()) & (actual <= upper.to_numpy())
    assert 0.9 < covered[missing].mean() < 0.99


def test_bpmf_temporal_prior_validation():
    data = simulate_smooth_timeseries(n_times=40)
    model = BPMF(data, n_mask_items=0.5, random_state=0, verbose=False)
    with pytest.raises(ValueError, match="temporal order"):
        model.fit(n_factors=3, temporal_order=3)


def test_bpmf_user_noise():
    """With `user_noise` the model recovers which users are noisy, predicts the underlying ratings better because noisy users count for less, and gives every user reasonable interval coverage"""
    rng = np.random.RandomState(0)
    n_users, n_items = 60, 80
    signal = 50 + 10 * rng.normal(size=(n_users, 3)) @ rng.normal(size=(3, n_items))
    true_std = np.exp(rng.normal(np.log(5), 0.8, size=n_users))
    data = pd.DataFrame(signal + rng.normal(size=signal.shape) * true_std[:, None])

    shared = BPMF(data, n_mask_items=0.5, random_state=0, verbose=False)
    shared.fit(n_factors=3, clip_predictions=False)
    assert shared.user_noise_std is None
    per_user = BPMF(data, mask=shared.mask, random_state=0, verbose=False)
    per_user.fit(n_factors=3, user_noise=True, clip_predictions=False)

    assert list(per_user.user_noise_std.index) == list(data.index)
    assert np.corrcoef(per_user.user_noise_std, true_std)[0, 1] > 0.9

    missing = ~shared.mask.to_numpy()

    def signal_rmse(model):
        return np.sqrt(np.mean((model.predictions.to_numpy() - signal)[missing] ** 2))

    assert signal_rmse(per_user) < 0.75 * signal_rmse(shared)

    def worst_user_coverage(model):
        lower, upper = model.prediction_interval(level=0.95)
        actual = data.to_numpy()
        covered = (actual >= lower.to_numpy()) & (actual <= upper.to_numpy())
        return ((covered & missing).sum(axis=1) / missing.sum(axis=1)).min()

    assert worst_user_coverage(shared) < 0.6
    assert worst_user_coverage(per_user) > 0.7

    # Noisier users get wider intervals
    width = per_user.predictive_std.mean(axis=1)
    assert np.corrcoef(width, true_std)[0, 1] > 0.9


def test_bpmf_slow_features():
    """Slow features computed from a sparse fit recover time courses with known timescales, ordered slowest first, and which users' ratings change slowly"""
    rng = np.random.RandomState(0)
    n_users, n_times, rhos = 40, 400, [0.995, 0.95, 0.6]
    courses = np.zeros((n_times, len(rhos)))
    for j, rho in enumerate(rhos):
        value = rng.normal()
        for t in range(n_times):
            value = rho * value + np.sqrt(1 - rho**2) * rng.normal()
            courses[t, j] = value
    courses = (courses - courses.mean(axis=0)) / courses.std(axis=0)
    weights = 8 * rng.normal(size=(n_users, 3)) * rng.uniform(0.3, 1.7, (n_users, 3))
    signal = 50 + weights @ courses.T
    data = pd.DataFrame(signal + 5 * rng.normal(size=signal.shape))
    step = np.mean(np.diff(courses, axis=0) ** 2, axis=0)
    true_user_autocorr = 1 - (weights**2 @ step / (weights**2).sum(axis=1)) / 2

    model = BPMF(data, n_mask_items=0.5, random_state=0, verbose=False)
    with pytest.raises(ValueError):
        model.slow_features()
    model.fit(n_factors=8, temporal_order=1, clip_predictions=False)
    out = model.slow_features(n_components=3)

    assert out["features"].shape == (n_times, 3)
    assert out["weights"].shape == (n_users, 3)
    assert list(out["users"].index) == list(data.index)
    features = out["features"].to_numpy()
    # Unit variance, uncorrelated, slowest first
    assert np.allclose(features.T @ features / n_times, np.eye(3), atol=1e-6)
    assert out["components"]["timescale"].is_monotonic_decreasing
    for j in range(3):
        assert abs(np.corrcoef(features[:, j], courses[:, j])[0, 1]) > 0.85
    # Features and weights reproduce the predicted curves
    curves = model._pred_mean - model._pred_mean.mean(axis=1, keepdims=True)
    rebuilt = out["weights"].to_numpy() @ features.T
    assert np.sqrt(np.mean((rebuilt - curves) ** 2)) < 0.1 * curves.std()
    assert np.corrcoef(out["users"]["autocorrelation"], true_user_autocorr)[0, 1] > 0.9

    # Defaults keep enough components to explain the requested variance
    assert model.slow_features(variance=0.9)["components"]["variance"].sum() >= 0.9


def simulate_tensor(
    n_users=40,
    n_contexts=3,
    n_items=50,
    rank=3,
    noise_std=0.5,
    scales=(1, 10, 100),
    seed=0,
):
    """Rank-`rank` CP tensor plus Gaussian noise, with each context on a different scale. Returns a dict of users x items dataframes and the true noise SD per context"""
    rng = np.random.RandomState(seed)
    U, T, V = (rng.normal(size=(n, rank)) for n in (n_users, n_contexts, n_items))
    signal = np.einsum("id,kd,jd->ikj", U, T, V)
    scales = np.array(scales, dtype=float)[None, :, None]
    X = (signal + rng.normal(scale=noise_std, size=signal.shape)) * scales + 3 * scales
    data = {f"context{k}": pd.DataFrame(X[:, k, :]) for k in range(n_contexts)}
    return data, noise_std * scales.ravel()


def test_bptf_fit_and_layout():
    """BPTF accepts a dict of dataframes or the equivalent wide dataframe and exposes the same interface as the other models"""
    data, _ = simulate_tensor()
    model = BPTF(data, n_mask_items=0.5, random_state=0, verbose=False)
    assert (model.n_users, model.n_contexts, model.n_items) == (40, 3, 50)
    assert model.data.shape == (40, 150)
    assert model.contexts == ["context0", "context1", "context2"]
    for context, frame in data.items():
        np.testing.assert_array_equal(model.data[context].to_numpy(), frame.to_numpy())

    model.fit(n_factors=3, n_samples=20, burn_in=10)
    assert model.is_fit
    assert model.predictions.shape == model.data.shape
    assert model.user_vecs.shape == (40, 3)
    assert model.item_vecs.shape == (3, 50)
    assert model.context_vecs.shape == (3, 3)
    assert list(model.noise_std.index) == model.contexts
    assert model.rhat.columns.equals(model.data.columns)
    assert model.error_history.shape == (30, 4)
    assert "n_contexts=3" in repr(model)
    verify_results(model.summary(), model)
    verify_transform(model)
    model.plot_predictions()
    model.plot_learning()
    plt.close("all")
    for metric in ["rmse", "mse", "mae", "correlation"]:
        scores = model.score_by_context(metric)
        assert list(scores.index) == model.contexts
        assert scores.notnull().all()

    # Predictions are clipped to each context's own observed range
    observed = model.data[model.mask]
    for context in model.contexts:
        assert model.predictions[context].min().min() >= observed[context].min().min()
        assert model.predictions[context].max().max() <= observed[context].max().max()

    # The wide layout round-trips as input, with a mask in either layout
    for mask in [model.mask, {c: model.mask[c] for c in model.contexts}]:
        again = BPTF(model.data, mask=mask, random_state=0, verbose=False)
        again.random_state = np.random.RandomState(5)
        model.random_state = np.random.RandomState(5)
        again.fit(n_factors=3, n_samples=20, burn_in=10)
        model.fit(n_factors=3, n_samples=20, burn_in=10)
        np.testing.assert_array_equal(
            again.predictions.to_numpy(), model.predictions.to_numpy()
        )


def test_bptf_validates_input():
    data, _ = simulate_tensor()
    with pytest.raises(ValueError, match="same users and items"):
        BPTF({**data, "extra": data["context0"].iloc[:, :-1]}, verbose=False)
    with pytest.raises(ValueError, match="same users and items"):
        BPTF({**data, "extra": data["context0"].iloc[:-1]}, verbose=False)
    with pytest.raises(ValueError, match="dictionary of users x items"):
        BPTF(data["context0"], verbose=False)
    with pytest.raises(ValueError, match="same users, contexts, and items"):
        mask = {c: frame.notnull() for c, frame in data.items() if c != "context0"}
        BPTF(data, mask=mask, verbose=False)
    model = BPTF(data, n_mask_items=0.5, random_state=0, verbose=False)
    model.fit(n_samples=5, burn_in=5)
    assert model.n_factors == 20
    with pytest.raises(NotImplementedError, match="dilation"):
        model.fit(dilate_by_nsamples=2)
    with pytest.raises(TypeError, match="n_factors"):
        model.fit(n_factors=0)
    unmasked = BPTF(data, verbose=False)
    with pytest.raises(ValueError, match="dense matrix"):
        unmasked.fit()


def test_bptf_recovers_known_structure():
    """On a CP tensor with known noise the model should estimate each context's noise, give calibrated intervals, and beat fitting each context separately"""
    data, noise_std = simulate_tensor()
    model = BPTF(data, n_mask_items=0.7, random_state=0, verbose=False)
    model.fit(n_factors=3, clip_predictions=False)

    np.testing.assert_allclose(model.noise_std.to_numpy(), noise_std, rtol=0.15)

    missing = ~model.mask.to_numpy()
    actual = model.data.to_numpy()
    lower, upper = model.prediction_interval(level=0.95)
    covered = (actual >= lower.to_numpy()) & (actual <= upper.to_numpy())
    assert 0.92 < covered[missing].mean() < 0.98

    tensor_rmse = model.score_by_context("rmse")
    for context in model.contexts:
        separate = BPMF(
            data[context], mask=model.mask[context], random_state=0, verbose=False
        )
        separate.fit(n_factors=3, clip_predictions=False)
        assert tensor_rmse[context] < separate.score("rmse").mean()


def test_bptf_temporal_prior():
    """When items are time-points with smooth shared time courses, the temporal prior recovers the underlying ratings better than treating time-points as exchangeable, with calibrated intervals"""
    rng = np.random.RandomState(0)
    n_users, n_contexts, n_times, rank = 30, 4, 200, 3
    courses = np.cumsum(rng.normal(size=(n_times, rank)), axis=0)
    courses = (courses - courses.mean(axis=0)) / courses.std(axis=0)
    signal = np.einsum(
        "id,kd,jd->ikj",
        rng.normal(size=(n_users, rank)),
        rng.normal(size=(n_contexts, rank)),
        courses,
    )
    signal = signal / signal.std()
    ratings = signal + 0.5 * rng.normal(size=signal.shape)
    data = {f"c{k}": pd.DataFrame(ratings[:, k]) for k in range(n_contexts)}
    truth = signal.reshape(n_users, -1)

    plain = BPTF(data, n_mask_items=0.9, random_state=0, verbose=False)
    plain.fit(n_factors=8, clip_predictions=False)
    missing = ~plain.mask.to_numpy()

    def signal_rmse(model):
        return np.sqrt(np.mean((model.predictions.to_numpy() - truth)[missing] ** 2))

    for order in [1, 2]:
        smooth = BPTF(data, mask=plain.mask, random_state=0, verbose=False)
        smooth.fit(n_factors=8, temporal_order=order, clip_predictions=False)
        assert smooth.temporal_order == order
        assert signal_rmse(smooth) < 0.75 * signal_rmse(plain)
        lower, upper = smooth.prediction_interval(level=0.95)
        actual = smooth.data.to_numpy()
        covered = (actual >= lower.to_numpy()) & (actual <= upper.to_numpy())
        assert 0.92 < covered[missing].mean() < 0.98
        # Each context's noise level is recovered
        assert np.allclose(smooth.noise_std, 0.5, atol=0.08)

    with pytest.raises(ValueError):
        BPTF(data, n_mask_items=0.5, verbose=False).fit(temporal_order=3)
