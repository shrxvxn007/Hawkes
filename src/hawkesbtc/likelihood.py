"""Conditional point-process likelihoods, with times expressed in seconds."""
import numpy as np
from numba import njit


@njit(cache=True, fastmath=False, nogil=True)
def _integral(beta, u):
    z = beta * u
    g = -np.expm1(-z) / beta
    if abs(z) < 1e-3:
        derivative = u * u * (-0.5 + z * (1 / 3 + z * (-1 / 8 + z / 30)))
    else:
        derivative = (u * np.exp(-z) - g) / beta
    return g, derivative


@njit(cache=True, fastmath=False, nogil=True)
def _history(history, beta):
    state = np.zeros(len(beta))
    derivative = np.zeros(len(beta))
    for t in history:
        for p in range(len(beta)):
            contribution = np.exp(beta[p] * t)
            state[p] += contribution
            derivative[p] += t * contribution
    return state, derivative


@njit(cache=True, fastmath=False, nogil=True)
def loglik_grad(times, duration, history, mu, alpha, beta, exposure, baseline_integral):
    """Return log likelihood and natural gradient ordered as mu, alpha, beta."""
    state, derivative = _history(history, beta)
    size = len(beta)
    gradient = np.zeros(1 + 2 * size)
    value = -mu * baseline_integral
    gradient[0] = -baseline_integral
    for p in range(size):
        g, dg = _integral(beta[p], duration)
        value -= alpha[p] * state[p] * g
        gradient[1 + p] -= state[p] * g
        gradient[1 + size + p] -= alpha[p] * (derivative[p] * g + state[p] * dg)

    previous = 0.0
    for i in range(len(times)):
        t = times[i]
        gap = t - previous
        intensity = mu * exposure[i]
        for p in range(size):
            decay = np.exp(-beta[p] * gap)
            derivative[p] = decay * (derivative[p] - gap * state[p])
            state[p] *= decay
            intensity += alpha[p] * state[p]
        if intensity <= 0:
            return -np.inf, np.zeros_like(gradient)
        value += np.log(intensity)
        gradient[0] += exposure[i] / intensity
        for p in range(size):
            g, dg = _integral(beta[p], duration - t)
            value -= alpha[p] * g
            gradient[1 + p] += state[p] / intensity - g
            gradient[1 + size + p] += alpha[p] * (derivative[p] / intensity - dg)
            state[p] += 1.0
        previous = t
    return value, gradient


@njit(cache=True, fastmath=False, nogil=True)
def grid_design(times, duration, history, beta):
    """Precompute fixed-decay states and integrated exposures once per window."""
    state, _ = _history(history, beta)
    design = np.empty((len(times), len(beta) + 1))
    integral = np.zeros(len(beta) + 1)
    for p in range(len(beta)):
        integral[p + 1] = state[p] * _integral(beta[p], duration)[0]
    previous = 0.0
    for i in range(len(times)):
        t = times[i]
        for p in range(len(beta)):
            state[p] *= np.exp(-beta[p] * (t - previous))
            design[i, p + 1] = state[p]
            state[p] += 1
            integral[p + 1] += _integral(beta[p], duration - t)[0]
        previous = t
    return design, integral


@njit(cache=True, fastmath=False, nogil=True)
def grid_loglik(parameters, design, integral):
    value = -np.dot(parameters, integral)
    gradient = -integral.copy()
    for row in design:
        intensity = 0.0
        for p in range(len(parameters)):
            intensity += row[p] * parameters[p]
        if intensity <= 0:
            return -np.inf, np.zeros_like(gradient)
        value += np.log(intensity)
        for p in range(len(parameters)):
            gradient[p] += row[p] / intensity
    return value, gradient


@njit(cache=True, fastmath=False, nogil=True)
def compensator_increments(times, history, mu, alpha, beta, baseline_increments):
    state, _ = _history(history, beta)
    tau = mu * baseline_increments.copy()
    previous = 0.0
    for i in range(len(times)):
        gap = times[i] - previous
        for p in range(len(beta)):
            tau[i] += alpha[p] * state[p] * _integral(beta[p], gap)[0]
            state[p] = state[p] * np.exp(-beta[p] * gap) + 1
        previous = times[i]
    return tau


@njit(cache=True, fastmath=False, nogil=True)
def state_at_boundaries(times, boundaries, beta):
    """Return post-event states at ascending boundaries, including boundary events."""
    state = np.zeros(len(beta))
    out = np.empty((len(boundaries), len(beta)))
    j = 0
    last = boundaries[0]
    if len(times):
        last = min(times[0], last)
    for i in range(len(boundaries)):
        boundary = boundaries[i]
        while j < len(times) and times[j] <= boundary:
            for p in range(len(beta)):
                state[p] = state[p] * np.exp(-beta[p] * (times[j] - last)) + 1
            last = times[j]
            j += 1
        for p in range(len(beta)):
            state[p] *= np.exp(-beta[p] * (boundary - last))
        last = boundary
        out[i] = state
    return out


def intensity_grid(times, grid, mu, alpha, beta, history=None):
    if history is not None:
        times = np.concatenate((history, times))
    return mu + state_at_boundaries(times, grid, beta) @ alpha
