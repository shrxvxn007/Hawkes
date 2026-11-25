"""Volatility-aware Algo Arena entry.

Run: python algo_arena_v2.py --data-dir /path/to/src --output predictions_v2.csv
Keep this file beside algo_arena.py. The data directory contains the official
sessions.py and the five challenge parquet files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

import algo_arena as arena


CUTOFF = arena.CUTOFF
HORIZON = arena.HORIZON
BASIS_POINTS = arena.BASIS_POINTS
WICK_SCALE = 0.45
GAP_SCALE = 0.10
POSITION_VOLATILITY_POWER = 0.20
NEW_LIKELIHOOD_SHARE = 0.75


def candle_energy(sessions, data: arena.ArenaData) -> np.ndarray:
    """Sum of squared, normalized wick and gap observations at each bar."""
    ins = sessions.get_ins_full_bars()
    oos = sessions.get_oos_data()

    def bar_field(name):
        long = ins.pivot(index="session", columns="bar_ix", values=name)
        train = long.reindex(index=data.ins_ids, columns=range(arena.SESSION_BARS)).to_numpy()
        test = np.stack(oos.loc[data.oos_ids, name])
        padding = arena.SESSION_BARS - test.shape[1]
        return np.vstack([train, np.pad(test, ((0, 0), (0, padding)), constant_values=np.nan)])

    o, high, low, close = (bar_field(field) for field in ("open", "high", "low", "close"))
    upper = BASIS_POINTS * np.log(high / np.maximum(o, close))
    lower = BASIS_POINTS * np.log(np.minimum(o, close) / low)
    return (upper**2 + lower**2) / WICK_SCALE**2 + (data.gap / GAP_SCALE)**2


class VolatilityPrior:
    def __init__(self, energies: np.ndarray, observations: int):
        self.grid = np.arange(14.0, 40.01, 0.25)
        self.variance = self.grid**2
        self.log_grid = np.log(self.grid)
        gains = self.log_likelihood(energies, observations)

        def objective(bounds):
            return -logsumexp(gains + self.log_density(bounds), axis=1).mean()

        fit = minimize(
            objective, [18.0, 34.0], bounds=[(15, 21), (30, 39)], method="L-BFGS-B",
        )
        if not fit.success:
            raise RuntimeError(f"Volatility prior did not converge: {fit.message}")
        self.prior = self.log_density(fit.x)

    def log_density(self, bounds) -> np.ndarray:
        low, high = bounds
        # Soften each edge over 0.2 bp. This keeps the posterior numerically smooth.
        lp = -np.logaddexp(0, (low - self.grid) / 0.2)
        lp -= np.logaddexp(0, (self.grid - high) / 0.2)
        return lp - logsumexp(lp)

    def log_likelihood(self, energies, observations) -> np.ndarray:
        return -observations * self.log_grid - 0.5 * energies[:, None] / self.variance

    def estimate(self, energies, observations) -> np.ndarray:
        weights = softmax(self.prior + self.log_likelihood(energies, observations), axis=1)
        return weights @ self.variance


def mixture_gain(curve, residual) -> np.ndarray:
    """Gaussian log-likelihood gain, before division by the noise variance."""
    return (curve @ residual[:, :, None]).squeeze(-1) - 0.5 * (curve**2).sum(axis=2)


class VolatilityAwareModel(arena.MarketModel):
    def __init__(self, data: arena.ArenaData, candle_squares: np.ndarray):
        super().__init__(data)
        self.candle_squares = candle_squares

    def fit(self, rows):
        super().fit(rows)
        data = self.data
        full_length = arena.SESSION_BARS
        curve = data.impulses(rows, self.effects, full_length)
        innovation = data.body[rows] - self.background(rows, full_length)
        base_energy = (innovation**2).sum(axis=1)
        candle_sq = self.candle_squares[rows].sum(axis=1)
        prior = np.log(np.maximum(data.full_prior[rows], 1e-99))
        gain = mixture_gain(self.company_weight @ curve, innovation)
        prev_variance = self.predict_bar_variance(rows)
        posterior = softmax(prior + gain / prev_variance[:, None], axis=1)
        innovation_sq = base_energy - 2 * (posterior * gain).sum(axis=1)

        # Each candle provides two wicks, one body and one gap. The opening gap
        # is zero by construction. During fitting, wick and gap alone identify
        # how the amplitude varies with volatility without reusing body noise.
        self.vol_prior = VolatilityPrior(candle_sq + innovation_sq, 4 * full_length - 1)
        variance = self.vol_prior.estimate(candle_sq, 3 * full_length - 1)
        self.variance_center = np.median(variance)
        relative_variance = np.log(variance / self.variance_center)

        gram = curve @ curve.transpose(0, 2, 1)
        path_cross = (curve @ innovation[:, :, None]).squeeze(-1)

        def objective(params):
            role_gap, amplitude, noise_power, news_power, noise_scale = params
            multiplier = amplitude * np.exp(news_power * relative_variance)
            weights = multiplier[:, None, None] * (
                arena.RELATED + role_gap * arena.PRIMARY_CONTRAST
            )
            explained = 2 * (weights @ path_cross[:, :, None]).squeeze(-1)
            explained -= (weights * (weights @ gram)).sum(axis=2)
            noise = noise_scale * variance * np.exp(noise_power * relative_variance)
            likelihood = logsumexp(prior + (explained - base_energy[:, None]) / (2 * noise[:, None]), axis=1)
            return np.mean(0.5 * full_length * np.log(noise) - likelihood)

        fit = minimize(
            objective, [1.25, 1.0, 0.0, 0.25, 1.0], method="L-BFGS-B",
            bounds=[(0.6, 2.1), (0.75, 1.3), (-0.3, 0.4), (-0.1, 1.1), (0.75, 1.35)],
        )
        if not fit.success:
            raise RuntimeError(f"Volatility-dependent news fit did not converge: {fit.message}")
        role_gap, self.amplitude, self.noise_power, self.news_power, self.body_noise_scale = fit.x
        self.body_company_weight = arena.RELATED + role_gap * arena.PRIMARY_CONTRAST

        news = self.amplitude * np.exp(self.news_power * relative_variance)
        by_role = news[:, None, None] * (self.body_company_weight @ curve)
        tape_risk = self.body_noise_scale * variance * np.exp(self.noise_power * relative_variance)
        inferred_role = softmax(prior + mixture_gain(by_role, innovation) / tape_risk[:, None], axis=1)
        news_explained = (inferred_role[:, :, None] * by_role).sum(axis=1)

        # Estimate the pull toward the starting price on mature parts of the
        # training sessions, where the mean-reversion rate is stable.
        stable = slice(35, 97)
        price = data.previous_close[rows, stable]
        residual = data.body[rows, stable] - news_explained[:, stable]
        w = 1 / variance[:, None]
        centered_price = price - (w * price).sum(axis=0) / w.sum()
        centered_residual = residual - (w * residual).sum(axis=0) / w.sum()
        late_reversion = (w * centered_price * centered_residual).sum() / (w * centered_price**2).sum()
        self.forecast_reversion = 0.5 * (late_reversion + self.reversion - 0.001)
        return self

    def forecast(self, rows) -> np.ndarray:
        data = self.data
        bars = CUTOFF + 1
        base_variance = self.predict_bar_variance(rows)
        base_drift = self.background(rows, bars)
        curves = data.impulses(rows, self.effects, bars)
        old_curve = self.company_weight @ curves
        old_residual = data.close_return[rows, :bars] - base_drift
        log_prior = np.log(np.maximum(data.early_prior[rows], 1e-99))
        old_role = softmax(
            log_prior + arena.POSTERIOR_TEMPERATURE * mixture_gain(old_curve, old_residual)
            / (base_variance * self.noise_scale)[:, None], axis=1,
        )

        candle_sq = self.candle_squares[rows, :bars].sum(axis=1)
        body_residual = data.body[rows, :bars] - base_drift
        gain = mixture_gain(old_curve, body_residual)
        body_sq = (body_residual**2).sum(axis=1) - 2 * (gain * old_role).sum(axis=1)
        variance = self.vol_prior.estimate(candle_sq + body_sq, 4 * bars - 1)

        vol_ratio = variance / self.variance_center
        predicted_impact = self.amplitude * vol_ratio**self.news_power
        adjusted_curve = predicted_impact[:, None, None] * (self.body_company_weight @ curves)
        bar_risk = self.body_noise_scale * variance * vol_ratio**self.noise_power
        adjusted_role = softmax(
            log_prior + arena.POSTERIOR_TEMPERATURE * mixture_gain(adjusted_curve, body_residual)
            / bar_risk[:, None], axis=1,
        )
        posterior = (1 - NEW_LIKELIHOOD_SHARE) * old_role + NEW_LIKELIHOOD_SHARE * adjusted_role

        remaining = data.remaining_impulses(rows, self.effects, self.reversion)
        impact_scale = vol_ratio**POSITION_VOLATILITY_POWER
        by_role = impact_scale[:, None] * (remaining @ self.company_weight.T)
        expected_news = (posterior * by_role).sum(axis=1)
        role_variance = (posterior * (by_role - expected_news[:, None])**2).sum(axis=1)
        pullback = ((1 + self.forecast_reversion)**HORIZON - 1) * data.log_close[rows, CUTOFF]
        # Account for arithmetic-return convexity and the average contribution
        # of headlines expected to arrive within the holding period.
        future_mean = 3 * (impact_scale - 1) + 0.5 * HORIZON * variance / BASIS_POINTS
        future_mean += 0.003 * (variance - self.variance_center)
        mean = expected_news + pullback + future_mean
        mean -= mean.mean()

        diffusion = HORIZON * (0.65 * variance + 0.35 * base_variance)
        horizon_variance = 0.85 * diffusion + 0.15 * np.median(diffusion)
        second_moment = horizon_variance + role_variance + mean**2
        return (mean / BASIS_POINTS) * np.median(second_moment) / second_moment


def solve(sessions, output: str | Path = "predictions_v2.csv") -> Path:
    data = arena.ArenaData(sessions)
    energies = candle_energy(sessions, data)
    indices = np.random.default_rng(6142026).permutation(len(data.ins_ids))
    holdout, development = np.sort(indices[:2000]), np.sort(indices[2000:])
    original = np.empty(len(indices))
    revised = np.empty(len(indices))

    with threadpool_limits(limits=2):
        for train, test in KFold(5, shuffle=True, random_state=8385).split(development):
            fit, validation = development[train], development[test]
            model = VolatilityAwareModel(data, energies).fit(fit)
            original[validation] = arena.MarketModel.forecast(model, validation)
            revised[validation] = model.forecast(validation)
        model = VolatilityAwareModel(data, energies).fit(development)
        original[holdout] = arena.MarketModel.forecast(model, holdout)
        revised[holdout] = model.forecast(holdout)
        for label, rows in [("Development CV", development), ("Reserved holdout", holdout)]:
            baseline = arena.sharpe(original[rows], data.target[rows])
            updated = arena.sharpe(revised[rows], data.target[rows])
            print(f"{label} ({len(rows):,} sessions)  original {baseline:.4f}  updated {updated:.4f}")

        lookup = dict(zip(data.ins_ids, revised, strict=True))

        def held_out_position(row):
            return lookup[row.name]

        results = sessions.run_ins_backtest(held_out_position)
        print(f"Official pooled backtest Sharpe {results['sharpe']:.4f}")

        all_train = np.arange(len(data.ins_ids))
        oos_rows = np.arange(len(data.ins_ids), data.num_sessions)
        positions = VolatilityAwareModel(data, energies).fit(all_train).forecast(oos_rows)

    if not np.isfinite(positions).all():
        raise ValueError("All predicted positions must be finite.")
    frame = pd.DataFrame({"session": data.oos_ids, "pred": positions})
    path = sessions.write_submission(prediction_df=frame, path=output)
    written = pd.read_csv(path)
    if (list(written.columns) != ["headline_id", "pred"]
            or not np.array_equal(written["headline_id"], data.oos_ids)
            or not np.isfinite(written["pred"]).all()
            or not np.allclose(written["pred"], positions, rtol=1e-12, atol=1e-15)):
        raise ValueError("Written submission failed verification.")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("predictions_v2.csv"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.data_dir.resolve()))

    import matplotlib

    matplotlib.use("Agg")
    import sessions
    from tqdm import tqdm

    tqdm.pandas(disable=True)
    solve(sessions, args.output)
