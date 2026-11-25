"""Algo Arena entry with a fitted response to older headlines.

Run: python algo_arena_v4.py --data-dir /path/to/src --output predictions_v4.csv
Keep this beside algo_arena.py, algo_arena_v2.py, and algo_arena_v3.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import solve as solve_ridge
from scipy.special import softmax
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

import algo_arena as arena
import algo_arena_v2 as v2
import algo_arena_v3 as v3


CUTOFF = arena.CUTOFF
BARS = CUTOFF + 1
HORIZON = arena.HORIZON
BASIS_POINTS = arena.BASIS_POINTS
LAG_BANDS = [(0, 0), (1, 3), (4, 6), (7, 9), (10, 10),
             (11, 14), (15, 21), (22, 35), (36, 59), (60, 89)]


def signed_events(data, rows, width, effects, visible_bars):
    session, company, bar, template = data.event_arrays(rows, visible_bars)
    values = effects[template]
    events = np.zeros((len(rows), 4, width, 2))
    np.add.at(events, (session, company, bar, 0), np.maximum(values, 0))
    np.add.at(events, (session, company, bar, 1), np.minimum(values, 0))
    return events


def lagged_events(events):
    length = events.shape[2]
    bars = np.arange(length)
    prefix = np.concatenate(
        [np.zeros((*events.shape[:2], 1, 2)), events.cumsum(axis=2)], axis=2,
    )
    for start, end in LAG_BANDS:
        yield (prefix[:, :, np.maximum(bars - start + 1, 0)]
               - prefix[:, :, np.maximum(bars - end, 0)])


class ArenaV4(v3.ArenaV3):
    def fit(self, rows: np.ndarray) -> ArenaV4:
        super().fit(rows)
        data = self.data
        length = arena.SESSION_BARS
        variance = self.vol_prior.estimate(self.candle_squares[rows].sum(axis=1), 299)
        vol_ratio = variance / self.variance_center
        noise = self.body_noise_scale * variance * vol_ratio**self.noise_power
        strength = self.amplitude * vol_ratio**self.news_power
        company_weight = strength[:, None, None] * self.body_company_weight
        impulse = data.impulses(rows, self.refined_effects, length)
        path_by_role = company_weight @ impulse
        body = data.body[rows]
        innovation = body - self.background(rows, length)
        gain = path_by_role * innovation[:, None, :] - 0.5 * path_by_role**2
        # Each estimate of the company role uses prices through the prior bar.
        history = np.pad(gain.cumsum(axis=2)[:, :, :-1], ((0, 0), (0, 0), (1, 0)))
        prior = np.log(np.maximum(data.full_prior[rows], 1e-99))
        posterior = softmax(prior[:, :, None] + 0.78 * history / noise[:, None, None], axis=1)
        weight = np.einsum("nht,nhc->nct", posterior, company_weight)
        price = data.previous_close[rows]
        residual = body - (impulse * weight).sum(axis=1) - self.forecast_reversion * price

        events = signed_events(data, rows, length, self.refined_effects, length)
        exposures = [(event * weight[:, :, :, None]).sum(axis=1) for event in lagged_events(events)]
        level = price / 200
        features = np.concatenate([level[:, :, None], (level**3)[:, :, None], *exposures], axis=2)
        mature = slice(24, 97)
        features = features[:, mature].copy()
        residual = residual[:, mature].copy()

        # Remove each bar's average and fit the remaining lag effects with ridge.
        fit_weight = 600 / variance
        feature_mean = (features * fit_weight[:, None, None]).sum(axis=0) / fit_weight.sum()
        response_mean = (residual * fit_weight[:, None]).sum(axis=0) / fit_weight.sum()
        features -= feature_mean
        residual -= response_mean
        design = features.reshape(-1, features.shape[-1])
        weights = np.repeat(fit_weight, features.shape[1])
        gram = design.T @ (weights[:, None] * design)
        penalty = 50000 * np.r_[1.0, 5.0, np.full(2 * len(LAG_BANDS), 2.0)]
        rhs = design.T @ (weights * residual.ravel())
        self.lag_coefficients = solve_ridge(gram + np.diag(penalty), rhs, assume_a="pos")
        return self

    def forecast_lags(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        data = self.data
        _, _, original = super().forecast_versions(rows)
        old_variance = self.predict_bar_variance(rows)
        drift = self.background(rows, BARS)
        body = data.body[rows, :BARS] - drift
        close = data.close_return[rows, :BARS] - drift
        prior = np.log(np.maximum(data.early_prior[rows], 1e-99))
        old_curve = self.company_weight @ data.impulses(rows, self.effects, BARS)
        old_role = softmax(
            prior + arena.POSTERIOR_TEMPERATURE * v2.mixture_gain(old_curve, close)
            / (old_variance * self.noise_scale)[:, None], axis=1,
        )

        candle_energy = self.candle_squares[rows, :BARS].sum(axis=1)
        body_energy = (body**2).sum(axis=1) - 2 * (old_role * v2.mixture_gain(old_curve, body)).sum(axis=1)
        volatility = self.vol_prior.estimate(candle_energy + body_energy, 4 * BARS - 1)
        relative = volatility / self.variance_center
        noise = self.body_noise_scale * volatility * relative**self.noise_power
        fitted_curve = (self.amplitude * relative**self.news_power)[:, None, None] * (
            self.body_company_weight @ data.impulses(rows, self.refined_effects, BARS)
        )
        role = softmax(
            prior + arena.POSTERIOR_TEMPERATURE * v2.mixture_gain(fitted_curve, body)
            / noise[:, None], axis=1,
        )
        posterior = (1 - v2.NEW_LIKELIHOOD_SHARE) * old_role + v2.NEW_LIKELIHOOD_SHARE * role

        scale = relative**v2.POSITION_VOLATILITY_POWER
        close_level = data.log_close[rows, CUTOFF]
        news_by_role = scale[:, None] * (
            data.remaining_impulses(rows, self.refined_effects, self.reversion) @ self.company_weight.T
        )
        news_mean = (posterior * news_by_role).sum(axis=1)
        role_variance = (posterior * (news_by_role - news_mean[:, None])**2).sum(axis=1)
        unexplained = body[:, -4:] - (posterior[:, :, None] * fitted_curve[:, :, -4:]).sum(axis=1)
        mean = (
            news_mean + v3.CONTINUATION * unexplained.sum(axis=1)
            + ((1 + self.forecast_reversion)**HORIZON - 1) * close_level
            + 3 * (scale - 1) + 0.5 * HORIZON * volatility / BASIS_POINTS
            + 0.003 * (volatility - self.variance_center)
        )
        diffusion = HORIZON * (0.65 * volatility + 0.35 * old_variance)
        diffusion = 0.85 * diffusion + 0.15 * np.median(diffusion)

        # Extend only the response to news already available at bar 49.
        events = signed_events(data, rows, BARS + HORIZON, self.refined_effects, BARS)
        weight = scale[:, None] * (posterior @ self.company_weight)
        exposures = [
            (block[:, :, BARS:, :] * weight[:, :, None, None]).sum(axis=(1, 2))
            for block in lagged_events(events)
        ]
        level = close_level / 200
        future = np.column_stack([HORIZON * level, HORIZON * level**3, *exposures])
        correction = 0.5 * (future @ self.lag_coefficients)

        def risk_weighted_position(estimate):
            center = estimate - estimate.mean()
            risk = diffusion + role_variance + center**2
            return center * np.median(risk) / (BASIS_POINTS * risk)

        positions = original + risk_weighted_position(mean + correction) - risk_weighted_position(mean)
        return original, positions


def solve(sessions, output: str | Path = "predictions_v4.csv") -> Path:
    data = arena.ArenaData(sessions)
    candles = v2.candle_energy(sessions, data)
    order = np.random.default_rng(6142026).permutation(len(data.ins_ids))
    reserved, development = np.sort(order[:2000]), np.sort(order[2000:])
    backtest = np.empty((2, len(order)))

    with threadpool_limits(limits=2):
        for train, validate in KFold(5, shuffle=True, random_state=8385).split(development):
            fit, test = development[train], development[validate]
            backtest[:, test] = ArenaV4(data, candles).fit(fit).forecast_lags(test)
        backtest[:, reserved] = ArenaV4(data, candles).fit(development).forecast_lags(reserved)
        for label, rows in [("Development CV", development), ("Reserved holdout", reserved)]:
            baseline, result = [arena.sharpe(p[rows], data.target[rows]) for p in backtest]
            print(f"{label} ({len(rows):,} sessions)  V3 {baseline:.5f}  V4 {result:.5f}")

        lookup = dict(zip(data.ins_ids, backtest[1], strict=True))

        def held_out_position(row):
            return lookup[row.name]

        result = sessions.run_ins_backtest(held_out_position)
        print(f"Official pooled backtest Sharpe {result['sharpe']:.5f}")

        fit = np.arange(len(data.ins_ids))
        test = np.arange(len(data.ins_ids), data.num_sessions)
        _, positions = ArenaV4(data, candles).fit(fit).forecast_lags(test)

    if not np.isfinite(positions).all():
        raise ValueError("Predictions must be finite.")
    frame = pd.DataFrame({"session": data.oos_ids, "pred": positions})
    output = sessions.write_submission(prediction_df=frame, path=output)
    saved = pd.read_csv(output)
    if (list(saved.columns) != ["headline_id", "pred"]
            or not np.array_equal(saved["headline_id"], data.oos_ids)
            or not np.isfinite(saved["pred"]).all()
            or not np.allclose(saved["pred"], positions, rtol=1e-12, atol=1e-15)):
        raise ValueError("CSV verification failed.")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("predictions_v4.csv"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.data_dir.resolve()))

    import matplotlib

    matplotlib.use("Agg")
    import sessions
    from tqdm import tqdm

    tqdm.pandas(disable=True)
    solve(sessions, args.output)
