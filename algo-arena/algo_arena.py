"""Algo Arena entry.

Run: python algo_arena.py --data-dir /path/to/src --output predictions.csv
The data directory contains the starter sessions.py and the five parquet files.
Dependencies: numpy, pandas, pyarrow, scipy, scikit-learn, matplotlib, attrs,
rich, and tqdm. In the starter notebook, use solve(sessions) after importing it.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.linalg import solve as solve_positive_definite
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, csr_matrix, hstack
from scipy.special import logsumexp, softmax
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits


CUTOFF = 49
HORIZON = 10
SESSION_BARS = 100
BASIS_POINTS = 10_000
EVENT_KERNEL = np.r_[0.5, np.ones(9), 0.5]
POSTERIOR_TEMPERATURE = 0.65
COMPANY_ROLES = np.array([
    (primary, unrelated)
    for primary in range(4)
    for unrelated in range(4)
    if primary != unrelated
])
COMPANY_MASK = np.eye(4)
UNRELATED = COMPANY_MASK[COMPANY_ROLES[:, 1]]
RELATED = 1 - UNRELATED
PRIMARY_CONTRAST = COMPANY_MASK[COMPANY_ROLES[:, 0]] - RELATED / 3

SECTOR_SUFFIXES = (
    ("Securities", "Capital", "Investments", "Holdings", "Asset Group",
     "Financial", "Partners", "Advisors"),
    ("Commerce", "Marketplace", "Retail Group", "Outlets", "Brands",
     "Stores", "Trading Co", "Goods"),
    ("Systems", "Microchips", "Labs", "Computing", "Software", "Networks",
     "Technologies", "Devices"),
    ("Fuels", "Power", "Resources", "Grid", "Renewables", "Solutions",
     "Industries", "Energy"),
    ("Sciences", "Genomics", "Biopharma", "Diagnostics", "Biotech",
     "Pharmaceuticals", "Therapeutics", "Biosciences"),
)
SECTOR = {suffix: i for i, names in enumerate(SECTOR_SUFFIXES) for suffix in names}
COMPANY_AND_NEWS = r"^([A-Z]\w+ [A-Z]\w+(?: Group| Co)?) (.*)$"
NEWS_ENTITIES = re.compile(
    r"Central Europe|North America|Latin America|Asia Pacific|Middle East|"
    r"Southeast Asia|Scandinavia|Europe|precision manufacturing|enterprise software|"
    r"automated logistics|process automation|digital payments|renewable storage|"
    r"cloud infrastructure|data analytics|wireless connectivity|supply chain optimization|"
    r"a global retailer|an international consortium|a top-tier research institute|"
    r"a leading cloud platform|a multinational manufacturer|a major logistics provider|"
    r"a national infrastructure agency|Global Innovation Summit|Annual Investor Conference|"
    r"Emerging Markets Forum|Capital Markets Day|Tech Leadership Summit|"
    r"Corporate Strategy Symposium|Chief Strategy Officer|Chief Operating Officer|CFO|CEO|CTO"
)


def role_prior(sectors: np.ndarray) -> np.ndarray:
    """Enumerate one primary, two sector peers, and one unrelated company."""
    probabilities = np.zeros((len(sectors), len(COMPANY_ROLES)))
    same_sector_draw = np.cumprod([1.0, 1 / 16, 1 / 15, 1 / 14])
    for i, (_, unrelated) in enumerate(COMPANY_ROLES):
        peers = sectors[:, np.arange(4) != unrelated]
        seen = peers >= 0
        seen_count = seen.sum(axis=1)
        common_sector = peers.max(axis=1)
        compatible = np.where(seen, peers, common_sector[:, None]) == common_sector[:, None]
        likelihood = same_sector_draw[seen_count] * compatible.all(axis=1)
        likelihood /= np.where(seen_count > 0, len(SECTOR_SUFFIXES), 1)

        # The unrelated name is drawn from the other 77 companies. It can
        # belong to the same sector, where 13 of the 16 names remain eligible.
        other = sectors[:, unrelated]
        chance_other = np.where(other == common_sector, 13 / (16 - seen_count), 1) / 77
        chance_other = np.where(seen_count == 0, 1 / 80, chance_other)
        probabilities[:, i] = likelihood * np.where(other >= 0, chance_other, 1)

    normalizer = probabilities.sum(axis=1, keepdims=True)
    if np.any(normalizer == 0):
        raise ValueError("A session's headlines do not match the four-company sector model.")
    return probabilities / normalizer


class ArenaData:
    def __init__(self, sessions):
        ins = sessions.get_ins_data()
        oos = sessions.get_oos_data()
        self.ins_ids = ins.index.to_numpy()
        self.oos_ids = oos.index.to_numpy()
        self.target = ins["returns"].to_numpy()
        self.num_sessions = len(ins) + len(oos)
        ids = pd.Index(np.r_[self.ins_ids, self.oos_ids])
        if not ids.is_unique:
            raise ValueError("Expected distinct session IDs across the two datasets.")

        long_bars = sessions.get_ins_full_bars()
        o, h, low, close = (
            np.vstack([
                long_bars.pivot(index="session", columns="bar_ix", values=column)
                .reindex(index=self.ins_ids, columns=range(SESSION_BARS))
                .to_numpy(),
                np.pad(np.stack(oos[column]), ((0, 0), (0, CUTOFF + 1)), constant_values=np.nan),
            ])
            for column in ("open", "high", "low", "close")
        )
        self.log_close = BASIS_POINTS * np.log(close)
        self.close_return = np.diff(self.log_close, axis=1, prepend=0)
        self.previous_close = np.column_stack([np.zeros(len(ids)), self.log_close[:, :-1]])
        self.body = BASIS_POINTS * np.log(close / o)
        self.gap = self.close_return - self.body
        self.price_range = BASIS_POINTS * np.log(h / low)
        self.wick = self.price_range - np.abs(self.body)

        observed_news = pd.DataFrame(
            [(session, bar, text)
             for session, texts, bars in oos[["headlines", "headline_bars"]].itertuples()
             for text, bar in zip(texts, bars, strict=True)],
            columns=["session", "bar_ix", "headline"],
        )
        headlines = pd.concat(
            [sessions.get_ins_full_headlines(), observed_news], ignore_index=True
        ).sort_values(["session", "bar_ix"], kind="stable")
        headlines["row"] = ids.get_indexer(headlines["session"])
        headlines[["company", "story"]] = headlines["headline"].str.extract(COMPANY_AND_NEWS)
        companies = headlines[["row", "company", "bar_ix"]].drop_duplicates(["row", "company"])
        companies = companies.assign(slot=companies.groupby("row").cumcount())
        if companies["slot"].ge(4).any() or headlines["company"].isna().any():
            raise ValueError("Unexpected company names or more than four names in a session.")
        headlines = headlines.merge(
            companies[["row", "company", "slot"]], on=["row", "company"], validate="many_to_one"
        )
        self.event_session = headlines["row"].to_numpy()
        self.event_bar = headlines["bar_ix"].to_numpy()
        self.event_company = headlines["slot"].to_numpy()
        normalized = (headlines["story"]
                      .str.replace(r"\d+(?:\.\d+)?", "#", regex=True)
                      .str.replace(NEWS_ENTITIES, "@", regex=True))
        templates, self.event_type = np.unique(normalized, return_inverse=True)
        self.num_types = len(templates)

        suffix = companies["company"].str.split(" ", n=1).str[1]
        sector = suffix.map(SECTOR)
        if sector.isna().any():
            raise ValueError(f"Unrecognized company suffixes: {sorted(suffix[sector.isna()].unique())}")
        full_sectors = np.full((len(ids), 4), -1, dtype=int)
        full_sectors[companies["row"], companies["slot"]] = sector
        visible = companies["bar_ix"] <= CUTOFF
        visible_companies = companies[visible]
        early_sectors = np.full_like(full_sectors, -1)
        early_sectors[visible_companies["row"], visible_companies["slot"]] = sector[visible]
        self.full_prior = role_prior(full_sectors)
        self.early_prior = role_prior(early_sectors)

        first_half = headlines["bar_ix"] <= CUTOFF
        positive = headlines["headline"].str.contains("secures", regex=False).astype(int)
        negative = headlines["headline"].str.contains("decline", regex=False).astype(int)
        self.keyword = np.bincount(
            self.event_session[first_half], weights=(positive - negative)[first_half],
            minlength=len(ids),
        )

    def risk_features(self) -> np.ndarray:
        prefix = slice(None, CUTOFF + 1)
        wick, body, gap, span = (
            x[:, prefix] for x in (self.wick, self.body, self.gap, self.price_range)
        )
        return np.column_stack([
            (wick**2).mean(axis=1), (body**2).mean(axis=1), 100 * (gap**2).mean(axis=1),
            (span**2).mean(axis=1), span.mean(axis=1)**2, wick.mean(axis=1)**2,
        ])

    def event_arrays(self, rows: np.ndarray, bar_limit: int):
        mask = np.isin(self.event_session, rows) & (self.event_bar < bar_limit)
        return (
            np.searchsorted(rows, self.event_session[mask]),
            self.event_company[mask], self.event_bar[mask], self.event_type[mask],
        )

    def training_design(self, rows: np.ndarray) -> csr_matrix:
        local, company, bar, template = self.event_arrays(rows, SESSION_BARS)
        delayed = bar[:, None] + np.arange(len(EVENT_KERNEL))
        valid = delayed < SESSION_BARS
        time_row = (local[:, None] * SESSION_BARS + delayed)[valid]
        type_column = np.broadcast_to(template[:, None], valid.shape)[valid]
        shape = (len(rows) * SESSION_BARS, self.num_types)
        probability = (self.full_prior[rows] @ RELATED)[local, company]
        near = coo_matrix(
            ((probability[:, None] * EVENT_KERNEL)[valid], (time_row, type_column)),
            shape=shape,
        ).tocsr()
        far = coo_matrix(
            (((1 - probability[:, None]) * EVENT_KERNEL)[valid], (time_row, type_column)),
            shape=shape,
        ).tocsr()
        other = np.column_stack([
            self.previous_close[rows].ravel(),
            np.ones(shape[0]),
            np.tile(np.arange(SESSION_BARS) / (CUTOFF + 1), len(rows)),
        ])
        return hstack([near, far, csr_matrix(other)], format="csr")

    def impulses(self, rows: np.ndarray, effects: np.ndarray, bar_limit: int) -> np.ndarray:
        local, company, bar, template = self.event_arrays(rows, bar_limit)
        delayed = bar[:, None] + np.arange(len(EVENT_KERNEL))
        valid = delayed < bar_limit
        event_index = ((local * 4 + company)[:, None] * bar_limit + delayed)[valid]
        impulse = (effects[template, None] * EVENT_KERNEL)[valid]
        return np.bincount(
            event_index, weights=impulse, minlength=len(rows) * 4 * bar_limit
        ).reshape(len(rows), 4, bar_limit)

    def remaining_impulses(
        self, rows: np.ndarray, effects: np.ndarray, reversion: float
    ) -> np.ndarray:
        local, company, bar, template = self.event_arrays(rows, CUTOFF + 1)
        days = np.arange(1, HORIZON + 1)
        lags = CUTOFF + days - bar[:, None]
        kernel = np.r_[EVENT_KERNEL, 0.0]
        decay = (1 + reversion) ** (HORIZON - days)
        remaining = (kernel[np.minimum(lags, len(EVENT_KERNEL))] * decay).sum(axis=1)
        return np.bincount(
            local * 4 + company, weights=effects[template] * remaining,
            minlength=len(rows) * 4,
        ).reshape(len(rows), 4)


class MarketModel:
    def __init__(self, data: ArenaData):
        self.data = data

    def fit(self, rows: np.ndarray) -> MarketModel:
        data = self.data
        features = data.risk_features()[rows]
        self.risk_scale = features.mean(axis=0)
        body_variance = (data.body[rows, CUTOFF + 1:] ** 2).mean(axis=1)
        self.risk = Ridge(alpha=18).fit(features / self.risk_scale, np.log(body_variance))
        bar_variance = self.predict_bar_variance(rows)

        design = data.training_design(rows)
        fit_bars = np.arange(2, SESSION_BARS - 1)
        design = design[(np.arange(len(rows))[:, None] * SESSION_BARS + fit_bars).ravel()]
        observed = data.close_return[np.ix_(rows, fit_bars)].ravel()
        weighted = design.multiply(np.repeat(600 / bar_variance, len(fit_bars))[:, None]).tocsr()
        penalty = np.r_[np.full(data.num_types, 60.0), np.full(data.num_types, 1600.0),
                        100.0, 1.0, 700.0]
        gram = (weighted.T @ design).toarray() + np.diag(penalty)
        coefficient = solve_positive_definite(gram, weighted.T @ observed, assume_a="pos")
        self.effects = coefficient[:data.num_types]
        self.reversion, self.intercept, self.time_drift = coefficient[-3:]

        # Estimate the relative weights by marginalizing over the unknown roles.
        curves = data.impulses(rows, self.effects, SESSION_BARS)
        residual = data.close_return[rows] - self.background(rows, SESSION_BARS)
        curve_gram = curves @ curves.transpose(0, 2, 1)
        curve_return = (curves @ residual[:, :, None]).squeeze(-1)
        residual_energy = (residual**2).sum(axis=1)
        log_prior = np.log(np.maximum(data.full_prior[rows], 1e-99))

        def negative_log_likelihood(parameters):
            gap, amplitude, noise_scale = parameters
            company_weight = amplitude * (RELATED + gap * PRIMARY_CONTRAST)
            signal_energy = ((company_weight @ curve_gram) * company_weight).sum(axis=2)
            likelihood = (curve_return @ company_weight.T - 0.5 * signal_energy)
            noise = bar_variance * noise_scale
            mixture = logsumexp(log_prior + likelihood / noise[:, None], axis=1)
            return np.mean(0.5 * residual_energy / noise - mixture) + 50 * np.log(noise_scale)

        fit = minimize(
            negative_log_likelihood, x0=[1.2, 1.0, 1.0], method="L-BFGS-B",
            bounds=[(0, 3), (0.8, 1.2), (0.7, 1.4)],
        )
        if not fit.success:
            raise RuntimeError(f"Company-weight optimization did not converge: {fit.message}")
        gap, amplitude, self.noise_scale = fit.x
        self.company_weight = amplitude * (RELATED + gap * PRIMARY_CONTRAST)
        return self

    def predict_bar_variance(self, rows: np.ndarray) -> np.ndarray:
        variance = np.exp(self.risk.predict(self.data.risk_features()[rows] / self.risk_scale))
        return np.clip(variance, 225, 1500)

    def background(self, rows: np.ndarray, bar_limit: int) -> np.ndarray:
        return (
            self.reversion * self.data.previous_close[rows, :bar_limit] + self.intercept
            + self.time_drift * np.arange(bar_limit) / (CUTOFF + 1)
        )

    def forecast(self, rows: np.ndarray) -> np.ndarray:
        data = self.data
        bar_limit = CUTOFF + 1
        variance = self.predict_bar_variance(rows)
        # All likelihood updates stop at the close of bar 49.
        curves = data.impulses(rows, self.effects, bar_limit)
        conditional_drift = self.company_weight @ curves
        residual = data.close_return[rows, :bar_limit] - self.background(rows, bar_limit)
        gain = ((conditional_drift @ residual[:, :, None]).squeeze(-1)
                - 0.5 * (conditional_drift**2).sum(axis=2))
        log_prior = np.log(np.maximum(data.early_prior[rows], 1e-99))
        posterior = softmax(
            log_prior + POSTERIOR_TEMPERATURE * gain / (self.noise_scale * variance[:, None]),
            axis=1,
        )

        remaining = data.remaining_impulses(rows, self.effects, self.reversion)
        by_role = remaining @ self.company_weight.T
        expected_news = (posterior * by_role).sum(axis=1)
        role_variance = (posterior * (by_role - expected_news[:, None])**2).sum(axis=1)
        pullback = ((1 + self.reversion)**HORIZON - 1) * data.log_close[rows, CUTOFF]
        mean = expected_news + pullback
        mean -= mean.mean()

        # Sharpe-optimal sizing is proportional to E[R | X] / E[R^2 | X].
        # Shrink the candle-based variance estimate toward the batch median.
        horizon_variance = HORIZON * variance
        shrunk_variance = 0.85 * horizon_variance + 0.15 * np.median(horizon_variance)
        second_moment = shrunk_variance + role_variance + mean**2
        return (mean / BASIS_POINTS) * np.median(second_moment) / second_moment


def sharpe(predictions: np.ndarray, returns: np.ndarray) -> float:
    pnl = predictions * returns
    return float(np.sqrt(252) * pnl.mean() / pnl.std(ddof=1))


def solve(sessions, output: str | Path = "predictions.csv") -> Path:
    data = ArenaData(sessions)
    order = np.random.default_rng(6142026).permutation(len(data.ins_ids))
    holdout = np.sort(order[:2000])
    development = np.sort(order[2000:])
    out_of_fold = np.empty(len(data.ins_ids))

    with threadpool_limits(limits=2):
        for train, validate in KFold(5, shuffle=True, random_state=8385).split(development):
            fit, test = development[train], development[validate]
            out_of_fold[test] = MarketModel(data).fit(fit).forecast(test)
        out_of_fold[holdout] = MarketModel(data).fit(development).forecast(holdout)

        for label, rows in [("Development CV", development), ("Final holdout", holdout)]:
            y = data.target[rows]
            print(f"{label} ({len(rows):,} sessions)  "
                  f"model {sharpe(out_of_fold[rows], y):.4f}  "
                  f"keyword {sharpe(data.keyword[rows], y):.4f}")

        lookup = dict(zip(data.ins_ids, out_of_fold, strict=True))

        def held_out_position(row):
            return lookup[row.name]

        results = sessions.run_ins_backtest(held_out_position)
        print(f"Official pooled held-out backtest Sharpe {results['sharpe']:.4f}")

        all_train = np.arange(len(data.ins_ids))
        test_rows = np.arange(len(all_train), data.num_sessions)
        positions = MarketModel(data).fit(all_train).forecast(test_rows)

    submission = pd.DataFrame({"session": data.oos_ids, "pred": positions})
    if not np.isfinite(positions).all():
        raise ValueError("All predicted positions must be finite.")
    path = sessions.write_submission(prediction_df=submission, path=output)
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
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.data_dir.resolve()))

    import matplotlib
    matplotlib.use("Agg")
    import sessions
    from tqdm import tqdm

    tqdm.pandas(disable=True)
    solve(sessions, args.output)
