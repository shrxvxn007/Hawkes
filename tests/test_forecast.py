import numpy as np
import pytest

from hawkesbtc.forecast import expected_count, expected_count_exp1
from hawkesbtc.simulate import ogata_exp


@pytest.mark.parametrize("alpha,beta", [(1.2, 2.), (0.99999999, 1.)])
def test_expected_count_agrees_with_exp1_closed_form(alpha, beta):
    result = expected_count(0.7, [alpha], [beta], [2.3], 20)
    assert result == pytest.approx(expected_count_exp1(0.7, alpha, beta, 2.3, 20), rel=1e-10)


def test_expected_count_agrees_with_simulation():
    mu, alpha, beta, state, horizon = 1.4, [1.2, 0.3], [3.0, 1.5], [2., 0.4], 6
    answer = expected_count(mu, alpha, beta, state, horizon)
    counts = np.array([len(ogata_exp(mu, alpha, beta, horizon, i, state)) for i in range(2000)])
    assert abs(counts.mean() - answer) < 3 * counts.std(ddof=1) / np.sqrt(len(counts))


def test_poisson_and_supercritical():
    assert expected_count(0.7, [0., 0.], [2., 1.], [1., 2.], 60) == pytest.approx(42)
    assert expected_count(1, [1.2], [1.], [1.], 3) > 3


def test_realized_variance_handles_repeated_midnight_trades():
    from datetime import date

    import pandas as pd

    from hawkesbtc.data import day_start_us
    from hawkesbtc.experiments import _realized_variance

    day = date(2024, 3, 6)
    raw = pd.DataFrame({"ts_us": day_start_us(day) + np.array([0, 0, 500, 60_000_000]),
                        "price": [100.0, 101.0, 103.0, 105.0]})
    variance = _realized_variance(raw, day)
    assert len(variance) == 1440
    assert variance[0] == pytest.approx(np.log(101 / 100)**2 + np.log(103 / 101)**2)
    assert variance[1] == 0.0
