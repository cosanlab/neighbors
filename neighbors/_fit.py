"""
Module that holds functions supporting various model methods. Not designed to be user-facing
"""

import numba as nb
import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded, solve_banded
from scipy.special import gammaln
from scipy.stats import wishart


@nb.njit(cache=True, nogil=True)
def temporal_cholesky(n_times, strength, order):
    """Cholesky factor of `I + strength * D'D`, where D takes differences of the given order between neighbouring time-points.

    The matrix is banded, with `order` off-diagonals on each side, because a time-point is only tied to its `order` nearest neighbours. So is its Cholesky factor, which is returned in lower banded storage: `band[k, t]` holds the entry in row `t + k`, column `t`. Factorizing costs time proportional to the number of time-points, and the factor can be reused for every `smooth_time_solve` with the same strength.

    Args:
        n_times (int): number of time-points
        strength (float): how strongly to penalize differences
        order (int): 1 penalizes changes between neighbouring time-points, 2 penalizes changes in the rate of change

    Returns:
        np.ndarray: (order + 1) x n_times lower banded Cholesky factor
    """

    stencil = np.array([-1.0, 1.0]) if order == 1 else np.array([1.0, -2.0, 1.0])
    band = np.zeros((order + 1, n_times))
    band[0, :] = 1.0
    # Each difference contributes the outer product of its stencil to the rows and columns of the time-points it spans
    for first in range(n_times - order):
        for a in range(order + 1):
            for b in range(a + 1):
                band[a - b, first + b] += strength * stencil[a] * stencil[b]

    # Banded Cholesky, in place, one column at a time
    for col in range(n_times):
        diag = band[0, col]
        for k in range(1, order + 1):
            if col - k >= 0:
                diag -= band[k, col - k] ** 2
        diag = np.sqrt(diag)
        band[0, col] = diag
        for below in range(1, order + 1):
            if col + below < n_times:
                value = band[below, col]
                for k in range(1, order - below + 1):
                    if col - k >= 0:
                        value -= band[below + k, col - k] * band[k, col - k]
                band[below, col] = value / diag
    return band


@nb.njit(cache=True, nogil=True)
def smooth_time_solve(values, chol):
    """Solve `(I + strength * D'D) new = values` for each column of `values`, in place, given the factor from `temporal_cholesky`. One forward and one backward sweep over time per column."""

    n_times, n_cols = values.shape
    order = chol.shape[0] - 1
    for col in range(n_cols):
        for t in range(n_times):
            value = values[t, col]
            for k in range(1, order + 1):
                if t - k >= 0:
                    value -= chol[k, t - k] * values[t - k, col]
            values[t, col] = value / chol[0, t]
        for t in range(n_times - 1, -1, -1):
            value = values[t, col]
            for k in range(1, order + 1):
                if t + k < n_times:
                    value -= chol[k, t] * values[t + k, col]
            values[t, col] = value / chol[0, t]


@nb.njit(cache=True, nogil=True)
def smooth_time(values, strength, order=1):
    """Smooth each column of `values` along its rows, in place, treating the rows as equally spaced time-points.

    This is the exact minimizer of `||new - values||^2 + strength * ||D new||^2`, where D takes differences between neighbouring time-points: the closest trajectory to the current one once those differences are penalized. In optimization terms it is the proximal step for that penalty. Unlike a gradient step on the penalty it is stable for any `strength`.

    With `order=1` the penalty is on changes from one time-point to the next, which pulls trajectories toward being flat. Every new value is then a weighted average (with non-negative weights) of the old ones, so a non-negative trajectory stays non-negative. With `order=2` the penalty is on changes in the rate of change, which pulls trajectories toward straight lines instead and leaves trends alone. That solution can overshoot, so it does not preserve non-negativity.

    Args:
        values (np.ndarray): time-points x columns array, modified in place
        strength (float): how strongly to penalize differences
        order (int): order of the differences that are penalized, 1 or 2
    """

    n_times = values.shape[0]
    if n_times <= order or strength <= 0:
        return
    smooth_time_solve(values, temporal_cholesky(n_times, strength, order))


@nb.njit(cache=True, nogil=True)
def _sgd_rmse(
    ratings,
    row_indices,
    col_indices,
    global_bias,
    user_bias,
    user_vecs,
    item_bias,
    item_vecs,
):
    """Root mean squared error of the current parameters over the given ratings"""

    n_factors = user_vecs.shape[1]
    total = 0.0
    for idx in range(len(ratings)):
        u = row_indices[idx]
        i = col_indices[idx]
        prediction = global_bias + user_bias[u] + item_bias[i]
        for f in range(n_factors):
            prediction += user_vecs[u, f] * item_vecs[i, f]
        total += (ratings[idx] - prediction) ** 2
    return np.sqrt(total / len(ratings))


@nb.njit(cache=True, nogil=True)
def sgd(
    ratings,
    row_indices,
    col_indices,
    seed,
    global_bias,
    data_range,
    tol,
    user_bias,
    user_vecs,
    user_bias_reg,
    user_fact_reg,
    item_bias,
    item_vecs,
    item_bias_reg,
    item_fact_reg,
    n_iterations,
    learning_rate,
    use_bias,
    temporal_reg,
    temporal_order,
    patience,
    val_tol,
    val_ratings,
    val_row_indices,
    val_col_indices,
    verbose,
):
    """SGD Update. This implementation is nearly identitical the the SVD implementation used by Simon Funk in the Netflix challenge and implemented in Surprise with a few small differences. We currently only support a single learning rate for all parameters (Surprise supports independent learning rates, but doesn't use them by default), we don't train in batched epochs but rather over *all* training data in each iteration, and we force user and item factor values to be >=0 after every update (projected SGD), so the factors are non-negative throughout training and not just at the end of it.

    The training data are passed as three aligned 1d arrays, one element per observed rating: `ratings[n]` is the rating at `[row_indices[n], col_indices[n]]`. `user_vecs` is users x factors and `item_vecs` is items x factors, i.e. both hold one contiguous row per user/item. Every update reads and writes one user's and one item's factors, so this layout keeps each update within two contiguous stretches of memory. The factor updates are written as explicit loops rather than array expressions because numba allocates a temporary array for every array sub-expression, which costs more than the arithmetic when it happens once per rating.

    `user_bias`, `user_vecs`, `item_bias` and `item_vecs` are updated in place. With `use_bias=False` the bias terms are never updated, so they stay at whatever was passed in (zeros for a model without biases).

    With `temporal_reg > 0` the items are treated as equally spaced time-points and the loss gains a penalty of `temporal_reg / 2` times the squared differences (of order `temporal_order`) between neighbouring time-points' item vectors, and the same for the item biases. It is applied once per pass over the training data by `smooth_time_solve`, to every time-point at once. That matters for time-points with no ratings at all: the per-rating updates never touch them, so this is the only thing that moves their factors, and it sets them by interpolating between their neighbours.

    Stopping. After every pass the training error is recomputed from the parameters as they stand at the end of the pass (the errors seen *during* a pass each come from a different set of parameters, so their average does not describe any one model). Training stops when that error has changed by less than `tol` on `patience` passes in a row. If validation ratings are given (`val_ratings` not empty) their error is tracked too and returned as `val_history`, and training also stops once it has been more than a fraction `val_tol` above its lowest value on `patience` passes in a row.
    """

    n_ratings = len(ratings)
    n_val = len(val_ratings)
    n_factors = user_vecs.shape[1]
    n_items = item_vecs.shape[0]
    error_history = np.zeros(n_iterations)
    val_history = np.zeros(n_iterations if n_val > 0 else 0)
    converged = False
    last_e = 0.0
    e = 0.0
    error_is_nan = False
    norm_rmse = np.inf
    delta = np.inf
    this_iter = 0
    n_small_changes = 0
    best_val = np.inf
    n_worse = 0
    smoothing = temporal_reg > 0 and n_items > temporal_order
    chol = temporal_cholesky(
        n_items if smoothing else 1, learning_rate * temporal_reg, temporal_order
    )
    np.random.seed(seed)
    for this_iter in range(n_iterations):
        # Generate shuffled order to loop over training data
        training_indices = np.arange(n_ratings)
        np.random.shuffle(training_indices)

        if verbose and this_iter > 0 and this_iter % 10 == 0:
            disp_norm_error = np.round(100 * norm_rmse, 2)
            # Numba doesn't like f-strings
            print(
                "Iter:",
                this_iter,
                " Norm RMSE:",
                disp_norm_error,
                "%  Delta Convg:",
                delta,
                "||",
                tol,
            )

        # Loop over every data point in the training set, make a prediction, calculate error, and update biases and vectors
        # Very similar to Surprise's SVD implementation: https://github.com/NicolasHug/Surprise/blob/master/surprise/prediction_algorithms/matrix_factorization.pyx#L159
        for idx in training_indices:
            u = row_indices[idx]
            i = col_indices[idx]

            prediction = global_bias + user_bias[u] + item_bias[i]
            for f in range(n_factors):
                prediction += user_vecs[u, f] * item_vecs[i, f]

            e = ratings[idx] - prediction  # error
            # Check if predictions have exploded resulting in NaN or infinite errors
            # and prevent propagation but breaking early
            if not np.isfinite(e):
                error_is_nan = True
                break

            # Update biases
            if use_bias:
                user_bias[u] += learning_rate * (e - user_bias_reg * user_bias[u])
                item_bias[i] += learning_rate * (e - item_bias_reg * item_bias[i])

            # Update latent factors. Both gradients are evaluated at the factor values from before this update, as in Funk SVD and Surprise: https://github.com/NicolasHug/Surprise/blob/master/surprise/prediction_algorithms/matrix_factorization.pyx#L220
            # Then force non-negativity by projecting each updated value back to >= 0. The comparisons are written so that NaNs are left alone and surface in the error check above
            for f in range(n_factors):
                user_fact = user_vecs[u, f]
                item_fact = item_vecs[i, f]
                new_user_fact = user_fact + learning_rate * (
                    e * item_fact - user_fact_reg * user_fact
                )
                new_item_fact = item_fact + learning_rate * (
                    e * user_fact - item_fact_reg * item_fact
                )
                if new_user_fact < 0:
                    new_user_fact = 0.0
                if new_item_fact < 0:
                    new_item_fact = 0.0
                user_vecs[u, f] = new_user_fact
                item_vecs[i, f] = new_item_fact

        # Pull neighbouring time-points' factors (and biases) toward each other
        if smoothing and not error_is_nan:
            smooth_time_solve(item_vecs, chol)
            # Only first-order smoothing is guaranteed to keep factors non-negative
            if temporal_order > 1:
                for i in range(n_items):
                    for f in range(n_factors):
                        if item_vecs[i, f] < 0:
                            item_vecs[i, f] = 0.0
            if use_bias:
                smooth_time_solve(item_bias.reshape(n_items, 1), chol)

        # Training error of the parameters as they stand after this pass, normalized with respect to the range of the dataset
        if not error_is_nan:
            norm_rmse = (
                _sgd_rmse(
                    ratings,
                    row_indices,
                    col_indices,
                    global_bias,
                    user_bias,
                    user_vecs,
                    item_bias,
                    item_vecs,
                )
                / data_range
            )
            error_is_nan = not np.isfinite(norm_rmse)

        # Check if error was nan
        if error_is_nan:
            converged = False
            # Drop the entries for this and later iterations, which were never computed
            error_history = error_history[:this_iter]
            val_history = val_history[: min(this_iter, len(val_history))]
            break
        error_history[this_iter] = norm_rmse

        stop = False
        if n_val > 0:
            val_error = (
                _sgd_rmse(
                    val_ratings,
                    val_row_indices,
                    val_col_indices,
                    global_bias,
                    user_bias,
                    user_vecs,
                    item_bias,
                    item_vecs,
                )
                / data_range
            )
            val_history[this_iter] = val_error
            if val_error < best_val:
                best_val = val_error
            # Stop on evidence of overfitting (validation error clearly above its best), not on a lack of improvement. The error after each pass jitters, so a slowly improving fit goes many passes without a new best
            if val_error > best_val * (1.0 + val_tol):
                n_worse += 1
            else:
                n_worse = 0
            stop = n_worse >= patience

        # Count how many passes in a row the training error has barely moved
        delta = np.abs(norm_rmse - last_e)
        if delta < tol:
            n_small_changes += 1
        else:
            n_small_changes = 0
        last_e = norm_rmse
        if n_small_changes >= patience or stop:
            converged = True
            error_history = error_history[: this_iter + 1]
            val_history = val_history[: min(this_iter + 1, len(val_history))]
            break

    return (
        error_history,
        val_history,
        converged,
        error_is_nan,
        this_iter,
        delta,
        norm_rmse,
        user_bias,
        user_vecs,
        item_bias,
        item_vecs,
    )


@nb.njit(cache=True, nogil=True)
def mult(X, M, W, H, data_range, eps, tol, n_iterations, verbose):
    """Lee & Seung (2001) multiplicative update rule with missing values masked out following Zhu (2016).

    X has missing entries set to 0 and M is a binary mask (1 = observed, 0 = missing). Multiplying the reconstruction W @ H by M in the denominators means missing entries contribute nothing to the update. Without it they would be fit as if they were observed zeros.
    """

    last_e = 0
    error_history = np.zeros(n_iterations)
    converged = False
    norm_rmse = np.inf
    delta = np.inf

    for this_iter in range(n_iterations):
        if verbose and this_iter > 0 and this_iter % 10 == 0:
            disp_norm_error = np.round(100 * norm_rmse, 2)
            # Numba doesn't like f-strings
            print(
                "Iter:",
                this_iter,
                " Norm RMSE:",
                disp_norm_error,
                "%  Delta Convg:",
                delta,
                "||",
                tol,
            )

        # Update H
        numer = W.T @ X
        denom = W.T @ (M * (W @ H)) + eps
        H *= numer
        H /= denom

        # Update W
        numer = X @ H.T
        denom = (M * (W @ H)) @ H.T + eps
        W *= numer
        W /= denom

        # Make prediction and get error over observed entries only
        errors = M * (X - W @ H)
        rmse = np.sqrt(np.sum(np.power(errors, 2)) / np.sum(M))

        # Normalize current error with respect to max of dataset
        norm_rmse = rmse / data_range
        error_history[this_iter] = norm_rmse

        # Compute delta to see if we should stop iterating
        delta = np.abs(np.abs(norm_rmse) - np.abs(last_e))
        if delta < tol:
            converged = True
            error_history = error_history[: this_iter + 1]
            break
        # Otherwise update the error
        last_e = norm_rmse

    return error_history, converged, this_iter, delta, norm_rmse, W, H


def _sample_normal_wishart(X, beta0, nu0, rs):
    """Draw a (mean, precision) pair from the Normal-Wishart posterior over the rows of X.

    The prior is mu0 = 0, W0 = I, so only the prior strength `beta0` and degrees of freedom `nu0` are free.
    """

    n, d = X.shape
    xbar = X.mean(axis=0)
    centered = X - xbar
    scatter = centered.T @ centered
    W_inv = np.eye(d) + scatter + (beta0 * n / (beta0 + n)) * np.outer(xbar, xbar)
    W = np.linalg.inv(W_inv)
    W = (W + W.T) / 2
    precision = np.atleast_2d(wishart.rvs(df=nu0 + n, scale=W, random_state=rs))
    mean_post = (n * xbar) / (beta0 + n)
    chol = np.linalg.cholesky((beta0 + n) * precision)
    mean = mean_post + np.linalg.solve(chol.T, rs.standard_normal(d))
    return mean, precision


def _sample_factors(R, W, other, mean, precision, rs):
    """Draw every row's factor vector from its Gaussian conditional in one batched solve.

    Args:
        R (np.ndarray): rows x cols ratings with missing entries set to 0
        W (np.ndarray): rows x cols observation precision of each entry, 0 where missing
        other (np.ndarray): cols x factors matrix of the factors being conditioned on
        mean (np.ndarray): prior mean of the factors being drawn
        precision (np.ndarray): prior precision of the factors being drawn
        rs (np.random.RandomState): random state
    """

    n, d = R.shape[0], other.shape[1]
    # Each row's precision is the prior precision plus the precision-weighted sum of outer products of the factors of the columns it observed. Flattening the outer products turns that sum into a single matrix product.
    outer = (other[:, :, None] * other[:, None, :]).reshape(-1, d * d)
    row_precision = precision[None] + (W @ outer).reshape(n, d, d)
    rhs = (W * R) @ other + precision @ mean
    chol = np.linalg.cholesky(row_precision)
    row_mean = np.linalg.solve(row_precision, rhs[..., None])[..., 0]
    z = rs.standard_normal((n, d))
    noise = np.linalg.solve(np.swapaxes(chol, 1, 2), z[..., None])[..., 0]
    return row_mean + noise


class _TemporalPrior:
    """Smoothness prior over the columns' factor vectors for data whose columns are equally spaced time-points.

    Instead of treating time-points as exchangeable, their factor vectors follow a random walk (`order=1`: neighbouring time-points have similar factors) or an integrated random walk (`order=2`: factors change at a similar rate from one time-point to the next, the discrete analogue of a cubic smoothing spline). The innovation precision is given a Wishart prior and sampled, so the amount of smoothing is learned from the data.

    All time-points are drawn jointly. Their posterior precision is block-banded, because each time-point is only tied to its `order` nearest neighbours on each side, so the draw costs a banded Cholesky factorization rather than a dense one.
    """

    def __init__(self, n_times, n_factors, order, ridge=1e-2):
        if order not in (1, 2):
            raise ValueError("temporal order must be 1 or 2")
        if n_times <= order:
            raise ValueError("need more time-points than the temporal order")
        self.T, self.d, self.order, self.ridge = n_times, n_factors, order, ridge
        self.D = np.diff(np.eye(n_times), n=order, axis=0)
        K = self.D.T @ self.D
        self.k_diags = [np.diagonal(K, -o).copy() for o in range(order + 1)]
        self.bandwidth = order * n_factors + n_factors - 1
        # Positions in scipy's lower banded storage for each block offset
        d = n_factors
        aa, bb = np.meshgrid(np.arange(d), np.arange(d), indexing="ij")
        self.index = []
        for o in range(order + 1):
            keep = (aa >= bb) if o == 0 else np.ones_like(aa, dtype=bool)
            a, b = aa[keep], bb[keep]
            t = np.arange(n_times - o)
            rows = np.broadcast_to(o * d + a - b, (len(t), len(a)))
            cols = t[:, None] * d + b[None, :]
            self.index.append((a, b, rows, cols))

    def sample_precision(self, V, rs):
        """Draw the innovation precision given the current factor trajectories"""
        diffs = self.D @ V
        W = np.linalg.inv(np.eye(self.d) + diffs.T @ diffs)
        W = (W + W.T) / 2
        df = self.d + diffs.shape[0]
        return np.atleast_2d(wishart.rvs(df=df, scale=W, random_state=rs))

    def sample_factors(self, Rt, Wt, U, precision, rs):
        """Draw all time-points' factor vectors jointly.

        Args:
            Rt (np.ndarray): times x users ratings with missing entries set to 0
            Wt (np.ndarray): times x users observation precision of each entry, 0 where missing
            U (np.ndarray): users x factors matrix
            precision (np.ndarray): innovation precision
            rs (np.random.RandomState): random state
        """

        T, d, bw = self.T, self.d, self.bandwidth
        outer = (U[:, :, None] * U[:, None, :]).reshape(-1, d * d)
        data_precision = (Wt @ outer).reshape(T, d, d)
        rhs = ((Wt * Rt) @ U).ravel()

        ab = np.zeros((bw + 1, T * d))
        for o, (a, b, rows, cols) in enumerate(self.index):
            block = self.k_diags[o][:, None, None] * precision[None]
            if o == 0:
                block = block + data_precision + self.ridge * np.eye(d)
            ab[rows, cols] = block[:, a, b]

        chol = cholesky_banded(ab, lower=True)
        mean = cho_solve_banded((chol, True), rhs)
        # Solve L^T x = z using the upper banded layout of L^T
        upper = np.zeros_like(chol)
        for k in range(bw + 1):
            upper[bw - k, k:] = chol[k, : T * d - k]
        noise = solve_banded((0, bw), upper, rs.standard_normal(T * d))
        return (mean + noise).reshape(T, d)


def bpmf_gibbs(
    R,
    M,
    n_factors,
    n_samples,
    burn_in,
    rs,
    beta0=2.0,
    a0=1.0,
    b0=1.0,
    verbose=False,
    temporal_order=None,
    user_noise=False,
):
    """Gibbs sampler for Bayesian probabilistic matrix factorization (Salakhutdinov & Mnih, 2008), with the observation precision sampled rather than fixed.

    Expects standardized ratings: R has missing entries set to 0 and M is a binary mask (1 = observed). Unlike `sgd` and `mult` this is plain numpy rather than numba: every step is a batched BLAS/LAPACK call, so there is no per-entry loop to compile.

    Args:
        R (np.ndarray): users x items standardized ratings, 0 where missing
        M (np.ndarray): users x items binary mask
        n_factors (int): number of latent factors
        n_samples (int): number of posterior samples to keep
        burn_in (int): number of initial sweeps to discard
        rs (np.random.RandomState): random state
        beta0 (float): strength of the prior on the factor means
        a0 (float): shape of the Gamma prior on the observation precision
        b0 (float): rate of the Gamma prior on the observation precision
        verbose (bool): print progress
        temporal_order (None/int): None treats items as exchangeable. 1 or 2 treats them as equally spaced time-points with a smoothness prior of that order; see `_TemporalPrior`
        user_noise (bool): give every user their own observation precision instead of one shared value. The precisions are drawn from a common Gamma distribution whose shape and rate are also sampled, so each user's estimate is shrunk toward the group and the amount of shrinkage is learned. Noisier users then count for less when the item factors are updated

    Returns:
        dict: posterior mean and variance of the predictions, posterior mean factors, mean noise variance (one value, or one per user with `user_noise`), and per-sweep training RMSE and observation precision
    """

    n_users, n_items = R.shape
    Rt = np.ascontiguousarray(R.T)
    real = M
    n_obs = real.sum()
    n_obs_user = real.sum(axis=1)
    U = 0.1 * rs.standard_normal((n_users, n_factors))
    V = 0.1 * rs.standard_normal((n_items, n_factors))
    alpha = np.ones((n_users, 1)) if user_noise else 1.0
    # Group-level Gamma(shape, rate) that the per-user precisions are drawn from
    group_shape, group_rate = 2.0, 2.0
    shape_grid = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0])
    temporal = (
        None
        if temporal_order is None
        else _TemporalPrior(n_items, n_factors, temporal_order)
    )

    pred_sum = np.zeros((n_users, n_items))
    pred_sq_sum = np.zeros((n_users, n_items))
    U_sum, V_sum = np.zeros_like(U), np.zeros_like(V)
    noise_var_sum = np.zeros(n_users) if user_noise else 0.0
    total = burn_in + n_samples
    rmse_history, alpha_history = np.zeros(total), np.zeros(total)

    for this_iter in range(total):
        W = alpha * M
        Wt = np.ascontiguousarray(W.T)

        mean_u, precision_u = _sample_normal_wishart(U, beta0, n_factors, rs)
        U = _sample_factors(R, W, V, mean_u, precision_u, rs)
        if temporal is None:
            mean_v, precision_v = _sample_normal_wishart(V, beta0, n_factors, rs)
            V = _sample_factors(Rt, Wt, U, mean_v, precision_v, rs)
        else:
            precision_v = temporal.sample_precision(V, rs)
            V = temporal.sample_factors(Rt, Wt, U, precision_v, rs)

        pred = U @ V.T
        sse_user = np.sum(real * (R - pred) ** 2, axis=1)
        sse = sse_user.sum()
        if user_noise:
            alpha = rs.gamma(
                group_shape + n_obs_user / 2, 1.0 / (group_rate + sse_user / 2)
            )
            # The rate has a conjugate Gamma update. The shape does not, so it is drawn from its conditional evaluated on a grid
            group_rate = rs.gamma(b0 + n_users * group_shape, 1.0 / (b0 + alpha.sum()))
            log_p = (
                n_users * (shape_grid * np.log(group_rate) - gammaln(shape_grid))
                + (shape_grid - 1) * np.log(alpha).sum()
            )
            p = np.exp(log_p - log_p.max())
            group_shape = rs.choice(shape_grid, p=p / p.sum())
            noise_var = 1.0 / alpha
            alpha = alpha[:, None]
        else:
            alpha = rs.gamma(a0 + n_obs / 2, 1.0 / (b0 + sse / 2))
            noise_var = 1.0 / alpha
        rmse_history[this_iter] = np.sqrt(sse / n_obs)
        alpha_history[this_iter] = np.mean(alpha)

        if this_iter >= burn_in:
            pred_sum += pred
            pred_sq_sum += pred**2
            U_sum += U
            V_sum += V
            noise_var_sum += noise_var

        if verbose and this_iter > 0 and this_iter % 50 == 0:
            phase = "burn-in" if this_iter < burn_in else "sampling"
            print(
                f"Iter: {this_iter} ({phase})  Train RMSE (std units): {rmse_history[this_iter]:.4f}  Noise precision: {alpha_history[this_iter]:.3f}"
            )

    pred_mean = pred_sum / n_samples
    return {
        "pred_mean": pred_mean,
        "pred_var": np.maximum(pred_sq_sum / n_samples - pred_mean**2, 0.0),
        "noise_var": noise_var_sum / n_samples,
        "U": U_sum / n_samples,
        "V": V_sum / n_samples,
        "rmse_history": rmse_history,
        "alpha_history": alpha_history,
    }


def bptf_gibbs(
    R,
    M,
    n_factors,
    n_samples,
    burn_in,
    rs,
    beta0=2.0,
    a0=1.0,
    b0=1.0,
    verbose=False,
    temporal_order=None,
):
    """Gibbs sampler for Bayesian probabilistic tensor factorization: a CP decomposition of a users x contexts x items tensor with the same priors as `bpmf_gibbs`, following Xiong et al., 2010 without their temporal smoothness prior.

    Conditional on the other two sets of factors, each set has the same Gaussian conditional as in the matrix case once the tensor is unfolded along that mode, so the sampler reuses `_sample_factors`. Each context gets its own observation precision.

    Args:
        R (np.ndarray): users x contexts x items standardized ratings, 0 where missing
        M (np.ndarray): users x contexts x items binary mask
        n_factors (int): number of latent factors
        n_samples (int): number of posterior samples to keep
        burn_in (int): number of initial sweeps to discard
        rs (np.random.RandomState): random state
        beta0 (float): strength of the prior on the factor means
        a0 (float): shape of the Gamma prior on the observation precisions
        b0 (float): rate of the Gamma prior on the observation precisions
        temporal_order (None/int): None treats items as exchangeable. 1 or 2 treats them as equally spaced time-points with a smoothness prior of that order on the item factors, shared by all contexts; see `_TemporalPrior`
        verbose (bool): print progress

    Returns:
        dict: posterior mean and variance of the predictions, posterior mean factors, mean noise variance per context, and per-sweep training RMSE
    """

    n_users, n_contexts, n_items = R.shape
    d = n_factors

    def unfold(X, mode):
        return np.ascontiguousarray(np.moveaxis(X, mode, 0).reshape(X.shape[mode], -1))

    def khatri_rao(A, B):
        return (A[:, None, :] * B[None, :, :]).reshape(-1, d)

    R_modes = [unfold(R, mode) for mode in range(3)]
    n_obs = M.sum(axis=(0, 2))
    U = 0.1 * rs.standard_normal((n_users, d))
    T = 0.1 * rs.standard_normal((n_contexts, d)) + 1.0
    V = 0.1 * rs.standard_normal((n_items, d))
    alpha = np.ones(n_contexts)
    temporal = (
        None if temporal_order is None else _TemporalPrior(n_items, d, temporal_order)
    )

    pred_sum, pred_sq_sum = np.zeros(R.shape), np.zeros(R.shape)
    U_sum, T_sum, V_sum = np.zeros_like(U), np.zeros_like(T), np.zeros_like(V)
    noise_var_sum = np.zeros(n_contexts)
    total = burn_in + n_samples
    rmse_history = np.zeros(total)

    for this_iter in range(total):
        W = M * alpha[None, :, None]
        W_modes = [unfold(W, mode) for mode in range(3)]

        mean, precision = _sample_normal_wishart(U, beta0, d, rs)
        U = _sample_factors(
            R_modes[0], W_modes[0], khatri_rao(T, V), mean, precision, rs
        )
        mean, precision = _sample_normal_wishart(T, beta0, d, rs)
        T = _sample_factors(
            R_modes[1], W_modes[1], khatri_rao(U, V), mean, precision, rs
        )
        if temporal is None:
            mean, precision = _sample_normal_wishart(V, beta0, d, rs)
            V = _sample_factors(
                R_modes[2], W_modes[2], khatri_rao(U, T), mean, precision, rs
            )
        else:
            # Each (user, context) pair is one series over time whose loading on the time-point factors is the product of its user and context vectors
            precision = temporal.sample_precision(V, rs)
            V = temporal.sample_factors(
                R_modes[2], W_modes[2], khatri_rao(U, T), precision, rs
            )

        pred = np.einsum("id,kd,jd->ikj", U, T, V)
        sse = np.sum(M * (R - pred) ** 2, axis=(0, 2))
        alpha = rs.gamma(a0 + n_obs / 2, 1.0 / (b0 + sse / 2))
        rmse_history[this_iter] = np.sqrt(sse.sum() / n_obs.sum())

        if this_iter >= burn_in:
            pred_sum += pred
            pred_sq_sum += pred**2
            U_sum += U
            T_sum += T
            V_sum += V
            noise_var_sum += 1.0 / alpha

        if verbose and this_iter > 0 and this_iter % 50 == 0:
            phase = "burn-in" if this_iter < burn_in else "sampling"
            print(
                f"Iter: {this_iter} ({phase})  Train RMSE (std units): {rmse_history[this_iter]:.4f}"
            )

    pred_mean = pred_sum / n_samples
    return {
        "pred_mean": pred_mean,
        "pred_var": np.maximum(pred_sq_sum / n_samples - pred_mean**2, 0.0),
        "noise_var": noise_var_sum / n_samples,
        "U": U_sum / n_samples,
        "T": T_sum / n_samples,
        "V": V_sum / n_samples,
        "rmse_history": rmse_history,
    }


def run_chains(sampler, n_chains, rs, *args, verbose=False, **kwargs):
    """Run independent Gibbs chains and pool them into one posterior.

    Each chain starts from its own random initialization, with a seed drawn from `rs`, so the pooled fit is still fully determined by `rs`. On sparse or spiky data the posterior can have several modes and a single chain tends to stay in one of them however long it runs, so pooling chains is the remedy rather than running longer.

    The pooled posterior is an equal mixture of the chains. Its mean is the average of the chain means, and its variance is the average within-chain variance plus the variance of the chain means, so cells where chains disagree get wider intervals.

    Factors are not pooled: they can be rotated or permuted differently in each chain without changing the predictions, so averaging them across chains is meaningless. The factors of the first chain are returned.

    Args:
        sampler (callable): `bpmf_gibbs` or `bptf_gibbs`
        n_chains (int): number of chains
        rs (np.random.RandomState): random state used to seed each chain
        *args: positional arguments for the sampler before `rs`: R, M, n_factors, n_samples, burn_in
        verbose (bool): print progress
        **kwargs: keyword arguments for the sampler

    Returns:
        dict: the sampler's outputs pooled across chains. Per-sweep histories become sweeps x chains arrays, and 'rhat' holds the Gelman-Rubin statistic for every prediction (None with a single chain)
    """

    n_samples = args[3]
    seeds = rs.randint(np.iinfo(np.int32).max, size=n_chains)
    outs = []
    for chain, seed in enumerate(seeds):
        if verbose and n_chains > 1:
            print(f"Chain {chain + 1} of {n_chains}")
        outs.append(
            sampler(*args, np.random.RandomState(seed), verbose=verbose, **kwargs)
        )

    means = np.stack([out["pred_mean"] for out in outs])
    within = np.mean([out["pred_var"] for out in outs], axis=0)
    pooled = dict(outs[0])
    pooled["pred_mean"] = means.mean(axis=0)
    pooled["pred_var"] = within + means.var(axis=0)
    pooled["noise_var"] = np.mean([out["noise_var"] for out in outs], axis=0)
    for name in ["rmse_history", "alpha_history"]:
        if name in pooled:
            pooled[name] = np.stack([out[name] for out in outs], axis=1)

    pooled["rhat"] = None
    if n_chains > 1 and n_samples > 1:
        # Gelman-Rubin on the predictions, which unlike the factors mean the same thing in every chain. The samplers return variances with denominator n, so rescale to the usual n - 1
        W = within * n_samples / (n_samples - 1)
        B_over_n = means.var(axis=0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rhat = np.sqrt(((n_samples - 1) / n_samples * W + B_over_n) / W)
        pooled["rhat"] = np.where(W > 0, rhat, np.nan)
    return pooled
