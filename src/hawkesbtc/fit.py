"""Maximum-likelihood estimators and per-window diagnostics."""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .diagnostics import criteria, ks_exponential
from .likelihood import compensator_increments, grid_design, grid_loglik, loglik_grad
from .seasonality import baseline_terms


@dataclass(frozen=True)
class FitResult:
    model: str
    mu: float
    alpha: tuple
    beta: tuple
    n: float
    se_n: float
    se_mu: float
    se_alpha: tuple
    se_beta: tuple
    loglik: float
    aic: float
    bic: float
    ks: float
    ks_p: float
    events: int
    duration_seconds: float
    n_ge_1: bool
    at_bound: bool
    optimizer_failure: bool
    hessian_not_pd: bool
    empty_window: bool
    restarts_near_best: int
    restarts_attempted: int
    restarts_converged: int
    optimizer_message: str
    runtime_seconds: float
    tau: np.ndarray = field(repr=False)
    grid_zero_weights: int | None = None
    grid_fast_edge_mass: float = np.nan
    grid_slow_edge_mass: float = np.nan

    def row(self):
        return {name: value for name, value in vars(self).items() if name != "tau"}


def _result(model, times, duration, history, terms, params, loglik, k, start,
            se_n=np.nan, se=None, at_bound=False, failure=False, hessian_bad=False,
            near=0, attempts=0, converged=0, message="", **grid_diagnostics):
    mu, alpha, beta = params
    alpha, beta = np.asarray(alpha, dtype=float), np.asarray(beta, dtype=float)
    n = float(np.sum(alpha / beta))
    if se is None:
        se = np.full(1 + 2 * len(alpha), np.nan)
    aic, bic = criteria(loglik, k, len(times))
    tau = compensator_increments(times, history, mu, alpha, beta, terms[2][:-1])
    ks, pvalue = ks_exponential(tau)
    return FitResult(model, float(mu), tuple(alpha), tuple(beta), n, se_n, float(se[0]),
                     tuple(se[1:1 + len(alpha)]), tuple(se[1 + len(alpha):]),
                     float(loglik), aic, bic, ks, pvalue, len(times), float(duration),
                     n >= 1, bool(at_bound), bool(failure), hessian_bad, not len(times),
                     near, attempts, converged, str(message), perf_counter() - start, tau,
                     **grid_diagnostics)


def _inputs(times, duration, history, start_seconds, profile):
    times = np.ascontiguousarray(times, dtype=float)
    history = np.asarray([] if history is None else history, dtype=float)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("window duration must be finite and positive")
    if len(times) and (not np.isfinite(times).all() or times[0] <= 0 or
                       times[-1] > duration or np.any(np.diff(times) <= 0)):
        raise ValueError("events must be strictly increasing in (0, duration]")
    if len(history) and (not np.isfinite(history).all() or np.any(history >= 0)):
        raise ValueError("history events must be finite and strictly before the window")
    return times, history, baseline_terms(times, duration, start_seconds, profile)


def fit_poisson(times, duration, history=None, *, start_seconds=0, profile=None):
    start = perf_counter()
    times, history, terms = _inputs(times, duration, history, start_seconds, profile)
    exposure, total, _ = terms
    mu = len(times) / total if total > 0 else 0.0
    impossible = bool(len(times) and (mu <= 0 or np.any(exposure <= 0)))
    if impossible:
        loglik = -np.inf
    else:
        loglik = float(np.log(mu * exposure).sum() - mu * total) if len(times) else 0.0
    se = [np.sqrt(len(times)) / total] if total > 0 else None
    return _result("Poisson", times, duration, history, terms, (mu, [], []),
                   loglik, 1, start, se=se, failure=impossible,
                   message="Seasonal baseline is zero at an observed event" if impossible else "")


def _hessian(gradient, point):
    out = np.empty((len(point), len(point)))
    for index in range(len(point)):
        step = 1e-4 * max(1.0, abs(point[index]))
        other = point.copy()
        other[index] += step
        plus = gradient(other)
        other[index] -= 2 * step
        out[:, index] = (plus - gradient(other)) / (2 * step)
    return (out + out.T) / 2


def _covariance(hessian):
    if not np.isfinite(hessian).all():
        return None
    try:
        factor = cho_factor(hessian)
        return cho_solve(factor, np.eye(len(hessian)))
    except np.linalg.LinAlgError:
        return None


def fit_exp(times, duration, history=None, *, components=1, seed=0, n_restarts=8,
            maxiter=2000, beta_max=1e4, start_seconds=0, profile=None):
    start = perf_counter()
    times, history, terms = _inputs(times, duration, history, start_seconds, profile)
    p = components
    beta_min = 4 / duration
    if p < 1 or n_restarts < 1 or beta_min > beta_max:
        raise ValueError("require positive components and restarts, with beta_max >= 4 / duration")
    low = np.log([1e-10] * (1 + p) + [beta_min] * p)
    high = np.log([1e6] * (1 + p) + [beta_max] * p)
    bounds = list(zip(low, high))
    scale = max(len(times), 1)

    def objective(log_params):
        params = np.exp(log_params)
        value, grad = loglik_grad(times, duration, history, params[0],
                                  params[1:1 + p], params[1 + p:], terms[0], terms[1])
        return -value / scale, -grad * params / scale

    rng = np.random.default_rng(seed)
    outcomes = []
    for _ in range(n_restarts):
        beta = np.sort(np.exp(rng.uniform(low[-1], high[-1], p)))[::-1]
        alpha = beta * rng.uniform(0.3, 0.8) / p
        mu = max(0.5 * len(times) / duration, 1e-10)
        guess = np.clip(np.log(np.r_[mu, alpha, beta]), low, high)
        outcomes.append(minimize(objective, guess, method="L-BFGS-B", jac=True,
                                 bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-12,
                                                         "gtol": 1e-8}))
    valid = [fit for fit in outcomes if np.isfinite(fit.fun)]
    best = min(valid, key=lambda fit: fit.fun) if valid else outcomes[0]
    params = np.exp(best.x)
    near = sum(abs(fit.fun - best.fun) * scale <= 1e-3 for fit in valid)
    fitted_decay = best.x[1 + p:]
    bound = np.any(np.isclose(fitted_decay, low[1 + p:], rtol=1e-6, atol=1e-6) |
                   np.isclose(fitted_decay, high[1 + p:], rtol=1e-6, atol=1e-6))
    masses = params[1:1 + p] / params[1 + p:]
    cov = _covariance(_hessian(lambda x: objective(x)[1] * scale, best.x))
    se_n = np.nan
    se = np.full(len(params), np.nan)
    if cov is not None:
        delta = np.r_[0.0, masses, -masses]
        se_n = float(np.sqrt(delta @ cov @ delta))
        se = params * np.sqrt(cov.diagonal())
    order = np.argsort(-params[1 + p:])
    output_order = np.r_[0, 1 + order, 1 + p + order]
    result_params = params[0], params[1 + order], params[1 + p + order]
    return _result(f"Exp-{p}", times, duration, history, terms, result_params,
                   -best.fun * scale, len(params), start, se_n=se_n, se=se[output_order],
                   at_bound=bound, failure=not (valid and best.success), hessian_bad=cov is None,
                   near=near, attempts=n_restarts, converged=sum(f.success for f in outcomes),
                   message=best.message)


def fit_expgrid(times, duration, history=None, *, grid_size=12, beta_max=1000,
                beta_min=1 / 300, maxiter=2000, start_seconds=0, profile=None):
    """Fit a concave fixed-decay likelihood. The optimum is unique when the
    event-intensity design has full column rank.
    """
    start = perf_counter()
    if not 0 < beta_min <= beta_max or grid_size < 2:
        raise ValueError("ExpGrid requires >= 2 grid points and 0 < beta_min <= beta_max")
    if 1 / beta_min > duration / 4:
        raise ValueError(f"ExpGrid longest timescale {1 / beta_min:.6g}s exceeds "
                         f"one-quarter of the window ({duration / 4:.6g}s)")
    times, history, terms = _inputs(times, duration, history, start_seconds, profile)
    beta = np.geomspace(beta_max, beta_min, grid_size)
    design, integral = grid_design(times, duration, history, beta)
    design[:, 0], integral[0] = terms[:2]
    scale = max(len(times), 1)

    def objective(params):
        value, grad = grid_loglik(params, design, integral)
        return -value / scale, -grad / scale

    mu = max(0.5 * len(times) / duration, 1e-8)
    lower = np.r_[1e-8, np.zeros(grid_size)]
    best = minimize(objective, np.r_[mu, 0.5 * beta / grid_size],
                    method="L-BFGS-B", jac=True, bounds=list(zip(lower, [None] * len(lower))),
                    options={"maxiter": maxiter, "maxcor": 40, "ftol": 1e-13, "gtol": 1e-8})
    # The information matrix is exact for the raw linear parameters.
    intensity = design @ best.x
    cov = None
    if np.all(intensity > 0):
        normalized = design / intensity[:, None]
        cov = _covariance(normalized.T @ normalized)
    se_n = np.nan
    se = None
    if cov is not None:
        delta = np.r_[0.0, 1 / beta]
        se_n = float(np.sqrt(delta @ cov @ delta))
        se = np.r_[np.sqrt(cov.diagonal()), np.zeros(grid_size)]
    alpha = best.x[1:]
    # Decays are fixed. Zero weights are valid active constraints of this model.
    return _result("ExpGrid", times, duration, history, terms, (best.x[0], alpha, beta),
                   -best.fun * scale, len(best.x), start, se_n=se_n, se=se,
                   failure=not (best.success and np.isfinite(best.fun)),
                   hessian_bad=cov is None, near=int(np.isfinite(best.fun)), attempts=1,
                   converged=int(best.success), message=best.message,
                   grid_zero_weights=int(np.count_nonzero(alpha <= 1e-8)),
                   grid_fast_edge_mass=float(alpha[0] / beta[0]),
                   grid_slow_edge_mass=float(alpha[-1] / beta[-1]))
