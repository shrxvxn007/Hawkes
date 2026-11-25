import numpy as np
import pytest
from scipy.integrate import quad

from hawkesbtc.likelihood import compensator_increments, loglik_grad
from hawkesbtc.seasonality import Seasonality, baseline_terms


@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("history_size", [0, 12])
def test_likelihood_and_compensator(p, history_size):
    rng = np.random.default_rng(21)
    times = np.sort(rng.uniform(0, 15, 50))
    history = np.sort(rng.uniform(-4, 0, history_size))
    duration, mu = 16, 1.2
    alpha = np.linspace(0.7, 1.1, p)
    beta = np.linspace(0.5, 3, p)
    all_times = np.r_[history, times]

    def intensity(t):
        past = all_times[all_times < t]
        return mu + (alpha * np.exp(-(t - past[:, None]) * beta)).sum()

    edges = np.r_[0, times, duration]
    integrated = sum(quad(intensity, left, right, epsabs=1e-10)[0]
                     for left, right in zip(edges[:-1], edges[1:]))
    direct = np.log([intensity(t) for t in times]).sum() - integrated
    exposure, total, increments = baseline_terms(times, duration)
    likelihood, _ = loglik_grad(times, duration, history, mu, alpha, beta, exposure, total)
    np.testing.assert_allclose(likelihood, direct, rtol=1e-8)
    tau = compensator_increments(times, history, mu, alpha, beta, increments[:-1])
    tail = quad(intensity, times[-1], duration)[0]
    np.testing.assert_allclose(tau.sum() + tail, integrated, rtol=1e-10)


@pytest.mark.parametrize("p", [1, 2, 3])
@pytest.mark.parametrize("history_size", [0, 12])
@pytest.mark.parametrize("seasonal", [False, True])
def test_analytic_gradient(p, history_size, seasonal):
    rng = np.random.default_rng(22)
    times = np.sort(rng.uniform(0, 15, 50))
    history = rng.uniform(-5, 0, history_size)
    profile = Seasonality(np.array([0.4, 1.2, 1.4]), 5) if seasonal else None
    exposure, total, _ = baseline_terms(times, 16, 3, profile)
    params = np.r_[1.2, np.linspace(0.7, 1.1, p), np.linspace(0.3, 3, p)]

    def evaluate(x):
        return loglik_grad(times, 16, history, x[0], x[1:1 + p], x[1 + p:], exposure, total)

    slopes = [(evaluate(params + v)[0] - evaluate(params - v)[0]) / (2e-5)
              for v in np.eye(len(params)) * 1e-5]
    np.testing.assert_allclose(evaluate(params)[1], slopes, rtol=1e-5, atol=1e-7)


def test_poisson_limit():
    times = np.array([1., 2., 4.])
    mu, duration = 1.3, 5.
    ll, _ = loglik_grad(times, duration, np.empty(0), mu, np.array([1e-14]), np.array([1.]),
                        np.ones(len(times)), duration)
    assert ll == pytest.approx(len(times) * np.log(mu) - mu * duration, abs=1e-12)
