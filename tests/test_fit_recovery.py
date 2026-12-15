import numpy as np
import pytest

from hawkesbtc.fit import fit_exp, fit_expgrid, fit_poisson
from hawkesbtc.simulate import ogata_exp


@pytest.mark.parametrize("alpha,beta", [([3], [5]), ([20, 0.5], [50, 2])])
def test_recovery_and_residuals(alpha, beta):
    truth = np.sum(np.array(alpha) / beta)
    duration = 50000 * (1 - truth)
    recovered = passed_ks = 0
    for seed in range(5):
        times = ogata_exp(1, alpha, beta, duration, seed + 11)
        fit = fit_exp(times, duration, components=len(alpha), seed=seed + 31)
        recovered += abs(fit.n - truth) < 0.03 and abs(fit.n - truth) <= 3 * fit.se_n
        passed_ks += fit.ks_p > 0.01
        assert not fit.optimizer_failure, fit.optimizer_message
        assert fit_poisson(times, duration).ks_p < 1e-6
    assert recovered >= 4
    assert passed_ks >= 4


def test_grid_recovers_branching_ratio():
    beta_grid = np.geomspace(1000, 1 / 300, 12)
    beta = beta_grid[5]
    times = ogata_exp(1, [0.6 * beta], [beta], 16000, 45)
    fit = fit_expgrid(times, 16000)
    assert abs(fit.n - 0.6) < 0.05
    assert fit.grid_zero_weights == sum(weight <= 1e-8 for weight in fit.alpha)
    assert fit.grid_zero_weights > 0
    assert not fit.at_bound
    assert fit.grid_slow_edge_mass == pytest.approx(fit.alpha[-1] / fit.beta[-1])


def test_window_rejects_slow_grid():
    with pytest.raises(ValueError, match="one-quarter"):
        fit_expgrid([2., 3.], 300)
