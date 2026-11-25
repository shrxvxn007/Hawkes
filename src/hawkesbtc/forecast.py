"""Conditional expected counts and out-of-sample forecast comparisons."""
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.special import xlogy
from scipy.stats import norm


def count_transition(alpha, beta, mu, horizon):
    alpha, beta = np.asarray(alpha, dtype=float), np.asarray(beta, dtype=float)
    size = len(alpha)
    matrix = np.zeros((size + 2, size + 2))
    matrix[:size, :size] = -np.diag(beta) + alpha[:, None]
    matrix[:size, size] = alpha * mu
    matrix[-1, :size] = 1
    matrix[-1, size] = mu
    with np.errstate(over="ignore", invalid="ignore"):
        return expm(matrix * horizon)[-1, :-1]


def expected_count(mu, alpha, beta, state, horizon):
    transition = count_transition(alpha, beta, mu, horizon)
    return float(transition @ np.r_[np.asarray(alpha) * state, 1.0])


def expected_count_exp1(mu, alpha, beta, state, horizon):
    rate = beta - alpha
    if rate <= 0:
        raise ValueError("the stationary Exp-1 expression requires alpha < beta")
    z = rate * horizon
    exposure = -np.expm1(-z) / rate
    if abs(z) < 1e-4:
        immigration = horizon**2 * (0.5 + z * (-1 / 6 + z * (1 / 24 - z / 120)))
    else:
        immigration = (horizon - exposure) / rate
    return mu * horizon + alpha * state * exposure + alpha * mu * immigration


def ewma_counts(counts, halflife):
    return pd.Series(counts, dtype=float).ewm(halflife=halflife, adjust=False).mean().to_numpy()


def dm_test(loss_difference, lag=5):
    """Two-sided normal-approximation DM test with Bartlett HAC weights."""
    d = np.asarray(loss_difference, dtype=float)
    if len(d) < 2 or not np.all(np.isfinite(d)):
        return np.nan, np.nan
    centered = d - d.mean()
    lag = min(lag, len(d) - 1)
    variance = np.dot(centered, centered) / len(d)
    for offset in range(1, lag + 1):
        variance += 2 * (1 - offset / (lag + 1)) * np.dot(
            centered[offset:], centered[:-offset]) / len(d)
    if variance <= 0:
        return np.nan, np.nan
    statistic = d.mean() / np.sqrt(variance / len(d))
    return statistic, 2 * norm.sf(abs(statistic))


def count_metrics(actual, prediction):
    prediction = np.maximum(prediction, np.finfo(float).tiny)
    error = np.asarray(actual, dtype=float) - prediction
    return {
        "mae": np.mean(np.abs(error)),
        "rmse": np.sqrt(np.mean(error**2)),
        "log_rmse": np.sqrt(np.mean((np.log1p(actual) - np.log1p(prediction))**2)),
        "poisson_deviance": 2 * np.mean(xlogy(actual, actual) - xlogy(actual, prediction) - error),
    }
