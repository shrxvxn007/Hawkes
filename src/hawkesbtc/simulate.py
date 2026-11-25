"""Two independent simulation methods for exponential Hawkes processes."""
from collections import deque

import numpy as np
from numba import njit


@njit(cache=True, fastmath=False)
def _ogata(mu, alpha, beta, duration, seed, initial_state):
    np.random.seed(seed)
    t = 0.0
    state = initial_state.copy()
    events = []
    upper = mu + np.dot(alpha, state)
    while upper > 0:
        wait = np.random.exponential(1 / upper)
        t += wait
        if t > duration:
            break
        state *= np.exp(-beta * wait)
        intensity = mu + np.dot(alpha, state)
        if np.random.random() * upper <= intensity:
            events.append(t)
            state += 1
            upper = intensity + alpha.sum()
        else:
            upper = intensity
    return np.array(events)


def ogata_exp(mu, alpha, beta, duration, seed, initial_state=None):
    alpha, beta = np.asarray(alpha, dtype=float), np.asarray(beta, dtype=float)
    state = np.zeros(len(beta)) if initial_state is None else np.asarray(initial_state, dtype=float)
    return _ogata(mu, alpha, beta, duration, seed % (2**32), state)


def cluster_exp(mu, alpha, beta, duration, seed, *, max_events=None):
    """Return event times and a Boolean indicator of whether each is an immigrant."""
    rng = np.random.default_rng(seed)
    beta = np.asarray(beta, dtype=float)
    mass = np.asarray(alpha) / beta
    n = mass.sum()
    immigrants = rng.uniform(0, duration, rng.poisson(mu * duration))
    if max_events is not None and len(immigrants) > max_events:
        raise OverflowError(f"Cluster simulation exceeded the {max_events:,}-event limit")
    times = immigrants.tolist()
    labels = [True] * len(times)
    queue = deque(times)
    while n > 0 and queue:
        parent = queue.popleft()
        count = rng.poisson(n)
        if not count:
            continue
        decays = rng.choice(beta, size=count, p=mass / n)
        children = parent + rng.exponential(1 / decays)
        children = children[children <= duration].tolist()
        if max_events is not None and len(times) + len(children) > max_events:
            raise OverflowError(f"Cluster simulation exceeded the {max_events:,}-event limit")
        times.extend(children)
        labels.extend([False] * len(children))
        queue.extend(children)
    order = np.argsort(times)
    return np.asarray(times)[order], np.asarray(labels, dtype=bool)[order]
