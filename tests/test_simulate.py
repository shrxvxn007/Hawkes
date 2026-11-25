import numpy as np

from hawkesbtc.simulate import cluster_exp, ogata_exp


def test_simulators_agree_with_stationary_count():
    mu, alpha, beta, duration = 1.25, [0.7, 0.4], [1.75, 2], 1500
    target = mu * duration / (1 - np.sum(np.array(alpha) / beta))
    ogata = np.array([len(ogata_exp(mu, alpha, beta, duration, seed)) for seed in range(96)])
    clusters = np.array([len(cluster_exp(mu, alpha, beta, duration, seed)[0])
                         for seed in range(200, 296)])
    errors = np.array([ogata.std(ddof=1), clusters.std(ddof=1)]) / np.sqrt(len(ogata))
    assert np.all(np.abs([ogata.mean() - target, clusters.mean() - target]) < 3 * errors)
    assert abs(ogata.mean() - clusters.mean()) < 3 * np.linalg.norm(errors)


def test_cluster_offspring_fraction():
    times, labels = cluster_exp(1, [2.8], [4.0], 15000, 31)
    assert np.all(np.diff(times) > 0)
    assert abs((~labels).mean() - 0.7) < 0.02
