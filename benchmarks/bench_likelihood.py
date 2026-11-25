"""Wall-clock timings, excluding JIT compilation. Run from the project root."""
from statistics import median
from time import perf_counter

import numpy as np

from hawkesbtc.fit import fit_exp
from hawkesbtc.likelihood import grid_design, grid_loglik, loglik_grad
from hawkesbtc.simulate import ogata_exp


def timed(function, repeats):
    best = []
    for _ in range(repeats):
        start = perf_counter()
        function()
        best.append(perf_counter() - start)
    return median(best)


def main():
    rng = np.random.default_rng(20261122)
    for count in (10_000, 100_000, 1_000_000):
        times = np.cumsum(rng.exponential(0.01, count))
        duration = times[-1] + 0.1
        exposure, history = np.ones(count), np.empty(0)
        for p in (1, 3):
            beta = np.geomspace(1000, 1, p)
            args = (times, duration, history, 20., 0.6 * beta / p, beta, exposure, duration)
            loglik_grad(*args)
            latency = timed(lambda: loglik_grad(*args), 5)
            print(f"N={count:>9,} Exp-{p}: {latency * 1000:8.2f} ms / likelihood and gradient")
        beta = np.geomspace(1000, 1 / 300, 12)
        args = (times, duration, history, beta)
        design, integral = grid_design(*args)
        design[:, 0], integral[0] = 1.0, duration
        params = np.r_[20., 0.6 * beta / len(beta)]
        grid_loglik(params, design, integral)
        design_time = timed(lambda: grid_design(*args), 3)
        latency = timed(lambda: grid_loglik(params, design, integral), 5)
        print(f"N={count:>9,} ExpGrid-12: {latency * 1000:8.2f} ms / objective"
              f" ({design_time * 1000:.2f} ms setup)")

    duration = 1800.
    times = ogata_exp(50_000 / duration * 0.4, [3.], [5.], duration, 20261122)
    fit_exp(times[:100], duration, n_restarts=1)
    latency = timed(lambda: fit_exp(times, duration, seed=20261122), 3)
    print(f"Exp-1, {len(times):,} events and 8 restarts: {latency:.3f} s")


if __name__ == "__main__":
    main()
