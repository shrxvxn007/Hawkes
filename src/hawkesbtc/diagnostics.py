"""Information criteria and time-rescaling diagnostics."""
import numpy as np
from scipy.stats import kstest


def criteria(loglik, parameters, events):
    aic = 2 * (parameters - loglik)
    bic = parameters * np.log(events) - 2 * loglik if events else np.nan
    return float(aic), float(bic)


def ks_exponential(tau):
    if not len(tau) or not np.all(np.isfinite(tau)):
        return np.nan, np.nan
    result = kstest(tau, "expon")
    return float(result.statistic), float(result.pvalue)


def qq_data(tau, max_points=2000):
    sample = np.sort(tau)
    indices = np.unique(np.linspace(0, max(0, len(sample) - 1),
                                    min(len(sample), max_points), dtype=int))
    return -np.log1p(-(indices + 0.5) / len(sample)), sample[indices]
