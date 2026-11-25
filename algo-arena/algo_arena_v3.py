"""Algo Arena entry with updated headline weights and price continuation.

Run: python algo_arena_v3.py --data-dir /path/to/src --output predictions_v3.csv
Keep this file beside algo_arena.py and algo_arena_v2.py. The data directory
contains the official sessions.py and five challenge parquet files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

import algo_arena as arena
import algo_arena_v2 as previous


BARS = arena.CUTOFF + 1
HORIZON = arena.HORIZON
BASIS_POINTS = arena.BASIS_POINTS
CONTINUATION = 0.013
V2_TILT = 0.22


class ArenaV3(previous.VolatilityAwareModel):
    def fit(self, rows: np.ndarray) -> ArenaV3:
        super().fit(rows)
        data = self.data
        variance = self.vol_prior.estimate(self.candle_squares[rows].sum(axis=1), 299)
        ratio = variance / self.variance_center
        noise = self.body_noise_scale * variance * ratio**self.noise_power
        strength = self.amplitude * ratio**self.news_power
        company_weights = strength[:, None, None] * self.body_company_weight
        body_residual = data.body[rows] - self.background(rows, arena.SESSION_BARS)
        log_prior = np.log(np.maximum(data.full_prior[rows], 1e-99))

        row, company, bar, template = data.event_arrays(rows, arena.SESSION_BARS)
        lagged = bar[:, None] + np.arange(len(arena.EVENT_KERNEL))
        observed = (lagged >= 3) & (lagged < arena.SESSION_BARS)
        bar_index = np.minimum(lagged, arena.SESSION_BARS - 1)
        event_weight = observed * arena.EVENT_KERNEL
        event_precision = (event_weight**2).sum(axis=1)
        batches = np.array_split(np.arange(len(row)), max(1, len(row) // 8000))
        differences = np.zeros_like(self.effects)

        # Use the full training paths to soft-assign each company's role and
        # refine each template's per-bar impact under those assignments.
        for _ in range(5):
            curves = data.impulses(rows, self.effects + differences, arena.SESSION_BARS)
            residual = body_residual[:, None, :] - company_weights @ curves
            role_log_likelihood = -0.5 * (residual**2).sum(axis=2) / noise[:, None]
            posterior = softmax(log_prior + role_log_likelihood, axis=1)
            score = np.zeros_like(self.effects)
            precision = np.zeros_like(self.effects)
            for batch in batches:
                i, j = row[batch], company[batch]
                weight = company_weights[i, :, j]
                local_residual = residual[
                    i[:, None, None], np.arange(len(arena.COMPANY_ROLES))[None, :, None],
                    bar_index[batch, None, :],
                ]
                weighted_residual = (local_residual * event_weight[batch, None, :]).sum(axis=2)
                responsibility = 600 * posterior[i] / noise[i, None]
                influence = (responsibility * weight * weighted_residual).sum(axis=1)
                information = (responsibility * weight**2).sum(axis=1) * event_precision[batch]
                score += np.bincount(template[batch], influence, minlength=data.num_types)
                precision += np.bincount(template[batch], information, minlength=data.num_types)
            differences += 0.7 * (score - 450 * differences) / (precision + 450)

        self.refined_effects = self.effects + differences
        counts = np.bincount(template, minlength=data.num_types)
        neutral = np.abs(self.refined_effects) < 1.3
        rare_directional = (counts < 500) & ~neutral
        self.refined_effects[neutral] *= 0.4
        rare = self.refined_effects[rare_directional]
        self.refined_effects[rare_directional] = 0.4 * rare + 0.6 * 3.9 * np.sign(rare)
        return self

    def forecast_versions(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        data = self.data
        baseline_variance = self.predict_bar_variance(rows)
        background = self.background(rows, BARS)
        baseline_curves = data.impulses(rows, self.effects, BARS)
        baseline_price = self.company_weight @ baseline_curves
        body = data.body[rows, :BARS] - background
        close = data.close_return[rows, :BARS] - background
        log_prior = np.log(np.maximum(data.early_prior[rows], 1e-99))

        old_gain = previous.mixture_gain(baseline_price, close)
        old_role = softmax(
            log_prior + arena.POSTERIOR_TEMPERATURE * old_gain
            / (baseline_variance * self.noise_scale)[:, None], axis=1,
        )
        baseline_body_gain = previous.mixture_gain(baseline_price, body)
        energy = (
            self.candle_squares[rows, :BARS].sum(axis=1) + (body**2).sum(axis=1)
            - 2 * (baseline_body_gain * old_role).sum(axis=1)
        )
        variance = self.vol_prior.estimate(energy, 4 * BARS - 1)
        vol_ratio = variance / self.variance_center
        bar_variance = self.body_noise_scale * variance * vol_ratio**self.noise_power
        strength = self.amplitude * vol_ratio**self.news_power
        learned_weights = strength[:, None, None] * self.body_company_weight

        position_scale = vol_ratio**previous.POSITION_VOLATILITY_POWER
        backdrop = (
            ((1 + self.forecast_reversion)**HORIZON - 1) * data.log_close[rows, arena.CUTOFF]
            + 3 * (position_scale - 1) + 0.5 * HORIZON * variance / BASIS_POINTS
            + 0.003 * (variance - self.variance_center)
        )
        diffusion = HORIZON * (0.65 * variance + 0.35 * baseline_variance)
        typical_risk = 0.85 * diffusion + 0.15 * np.median(diffusion)

        def position(effects, curves, continuation):
            company_drift = learned_weights @ curves
            gain = previous.mixture_gain(company_drift, body)
            vol_adjusted_role = softmax(
                log_prior + arena.POSTERIOR_TEMPERATURE * gain / bar_variance[:, None], axis=1,
            )
            share = previous.NEW_LIKELIHOOD_SHARE
            posterior = (1 - share) * old_role + share * vol_adjusted_role
            remaining = data.remaining_impulses(rows, effects, self.reversion)
            by_role = position_scale[:, None] * (remaining @ self.company_weight.T)
            news = (posterior * by_role).sum(axis=1)
            role_uncertainty = (posterior * (by_role - news[:, None])**2).sum(axis=1)

            # A small fraction of the last four bars' unexplained body move
            # tends to continue through the forecast horizon.
            explained_body = (posterior[:, :, None] * company_drift[:, :, -4:]).sum(axis=1)
            residual = (body[:, -4:] - explained_body).sum(axis=1)
            mean = news + backdrop + continuation * residual
            mean -= mean.mean()
            second_moment = typical_risk + role_uncertainty + mean**2
            return mean * np.median(second_moment) / (BASIS_POINTS * second_moment), second_moment

        v2_position, risk_weight = position(self.effects, baseline_curves, 0.0)
        refined_curves = data.impulses(rows, self.refined_effects, BARS)
        refined, _ = position(self.refined_effects, refined_curves, CONTINUATION)
        v1_position = arena.MarketModel.forecast(self, rows)
        old_pnl_energy = risk_weight @ (v1_position**2)
        new_pnl_energy = risk_weight @ (v2_position**2)
        if old_pnl_energy > 0 and new_pnl_energy > 0:
            risk_scale = np.sqrt(new_pnl_energy / old_pnl_energy)
            final = refined + V2_TILT * (v2_position - risk_scale * v1_position)
        else:
            final = refined
        return v2_position, refined, final


def solve(sessions, output: str | Path = "predictions_v3.csv") -> Path:
    data = arena.ArenaData(sessions)
    candle_squares = previous.candle_energy(sessions, data)
    order = np.random.default_rng(6142026).permutation(len(data.ins_ids))
    holdout, development = np.sort(order[:2000]), np.sort(order[2000:])
    validation = np.empty((3, len(order)))

    with threadpool_limits(limits=2):
        for train, validate in KFold(5, shuffle=True, random_state=8385).split(development):
            fit, test = development[train], development[validate]
            model = ArenaV3(data, candle_squares).fit(fit)
            validation[:, test] = model.forecast_versions(test)
        model = ArenaV3(data, candle_squares).fit(development)
        validation[:, holdout] = model.forecast_versions(holdout)
        for label, rows in [("Development CV", development), ("Reserved holdout", holdout)]:
            scores = [arena.sharpe(p[rows], data.target[rows]) for p in validation]
            print(f"{label} ({len(rows):,} sessions)  "
                  f"V2 {scores[0]:.4f}  refined {scores[1]:.4f}  final {scores[2]:.4f}")

        lookup = dict(zip(data.ins_ids, validation[-1], strict=True))

        def held_out_position(row):
            return lookup[row.name]

        result = sessions.run_ins_backtest(held_out_position)
        print(f"Official pooled backtest Sharpe {result['sharpe']:.4f}")
        ins_rows = np.arange(len(data.ins_ids))
        oos_rows = np.arange(len(data.ins_ids), data.num_sessions)
        model = ArenaV3(data, candle_squares).fit(ins_rows)
        positions = model.forecast_versions(oos_rows)[-1]

    if not np.isfinite(positions).all():
        raise ValueError("Predictions must be finite.")
    frame = pd.DataFrame({"session": data.oos_ids, "pred": positions})
    path = sessions.write_submission(prediction_df=frame, path=output)
    check = pd.read_csv(path)
    if (list(check.columns) != ["headline_id", "pred"]
            or not np.array_equal(check["headline_id"], data.oos_ids)
            or not np.isfinite(check["pred"]).all()
            or not np.allclose(check["pred"], positions, rtol=1e-12, atol=1e-15)):
        raise ValueError("CSV verification failed.")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("predictions_v3.csv"))
    opts = parser.parse_args()
    sys.path.insert(0, str(opts.data_dir.resolve()))

    import matplotlib

    matplotlib.use("Agg")
    import sessions
    from tqdm import tqdm

    tqdm.pandas(disable=True)
    solve(sessions, opts.output)
