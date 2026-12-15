"""Experiment orchestration, tidy outputs and run provenance."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from importlib.metadata import version
from itertools import chain
from pathlib import Path
from time import perf_counter
import calendar
import json
import logging
import subprocess

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from . import plots
from .config import day_range
from .data import (ArchiveUnavailable, SECONDS_PER_DAY, US_PER_SECOND, adjacent_times,
                   clean_day, day_start_us, load_day, processed_path, window_events)
from .diagnostics import qq_data
from .fit import FitResult, fit_exp, fit_expgrid, fit_poisson
from .forecast import count_metrics, count_transition, dm_test, ewma_counts
from .likelihood import intensity_grid, state_at_boundaries
from .seasonality import leave_one_out
from .simulate import cluster_exp

LOG = logging.getLogger(__name__)
FLAGS = ["n_ge_1", "at_bound", "optimizer_failure", "hessian_not_pd", "empty_window"]
FIT_COLUMNS = [key for key in FitResult.__annotations__ if key != "tau"] + [
    "date", "window_start", "window_end", "baseline", "history_events"]


@dataclass(frozen=True)
class Window:
    day: date
    start: float
    duration: int
    times: np.ndarray
    history: np.ndarray
    extra: dict


def _timestamp(day, seconds=0):
    return pd.Timestamp(day, tz="UTC") + pd.to_timedelta(seconds, unit="s")


class Run:
    def __init__(self, experiment, config, data_root, results_root, **options):
        self.config = config
        self.data_root = Path(data_root)
        self.started = perf_counter()
        self.options = options
        self.details = {}
        self.experiment = experiment
        config_bytes = json.dumps({"config": asdict(config), "options": options},
                                  sort_keys=True, default=str).encode()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.path = Path(results_root) / experiment / f"{stamp}-{sha256(config_bytes).hexdigest()[:8]}"
        self.path.mkdir(parents=True)

    def table(self, name, frame, csv=True):
        frame.to_parquet(self.path / f"{name}.parquet", index=False)
        if csv:
            frame.to_csv(self.path / f"{name}.csv", index=False)

    def json(self, name, content):
        (self.path / f"{name}.json").write_text(json.dumps(content, indent=2, default=str) + "\n")

    def figure(self, name, fig):
        for extension in ("png", "svg"):
            fig.savefig(self.path / f"{name}.{extension}", dpi=300)
        plt.close(fig)

    def finish(self, frame):
        self.table("fits", frame, csv=False)
        try:
            git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                               stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            git_hash = None
        self.json("metadata", {
            "experiment": self.experiment, "run_id": self.path.name,
            "config": asdict(self.config), "options": self.options, "git_hash": git_hash,
            "seed": self.config.seed, "runtime_seconds": perf_counter() - self.started,
            "at_bound_definition": "estimated decay rate within tolerance of a fit bound",
            "package_versions": {name: version(name) for name in
                                 ("numpy", "pandas", "pyarrow", "numba", "scipy",
                                  "matplotlib", "pyyaml", "requests")},
            **self.details,
        })
        return frame


def _compare_days(config):
    return day_range(config.dates.compare.start, config.dates.compare.end)


def _load_days(run, dates, side="all", config=None, *, cached_only=False):
    config = run.config if config is None else config
    dates = list(dates)
    loaded = {day: load_day(day, config, run.data_root, side) for day in dates}
    days_to_load = int(np.ceil(config.history_seconds / SECONDS_PER_DAY))
    missing_history = set()
    for day in dates:
        for distance in range(1, days_to_load + 1):
            previous = day - timedelta(days=distance)
            if previous in loaded or previous in missing_history:
                continue
            try:
                if cached_only and not processed_path(previous, config, run.data_root).is_file():
                    raise ArchiveUnavailable(str(previous))
                loaded[previous] = load_day(previous, config, run.data_root, side)
            except ArchiveUnavailable:
                missing_history.add(previous)
                LOG.warning("%s unavailable for pre-window history", previous)
    if missing_history:
        run.details["unavailable_history_days"] = sorted(set(
            run.details.get("unavailable_history_days", [])) | {str(day) for day in missing_history})
    return loaded


def _coverage(days, dates):
    return pd.DataFrame([{"date": str(day), "events": len(days[day].times),
                          "aggtrades": days[day].aggtrades,
                          "tie_fraction": days[day].tie_fraction,
                          "resolution_us": days[day].resolution_us} for day in dates])


def _regular_windows(dates, days, config, extra=None):
    duration = config.window_minutes * 60
    result = []
    for day in dates:
        all_times = adjacent_times(day, days, config.history_seconds)
        for start in range(0, SECONDS_PER_DAY, duration):
            times, history = window_events(all_times, start, duration, config.history_seconds)
            result.append(Window(day, start, duration, times, history, extra or {}))
    return result


def _fit(model, window, config, profile=None):
    seed = int(np.random.SeedSequence([config.seed, window.day.toordinal(),
                                      int(window.start) % (2**32)]).generate_state(1)[0])
    args = (window.times, window.duration, window.history)
    common = {"start_seconds": window.start, "profile": profile}
    if model == "Poisson":
        return fit_poisson(*args, **common)
    if model == "ExpGrid":
        grid = config.expgrid
        return fit_expgrid(*args, grid_size=grid.K, beta_max=grid.beta_max, beta_min=grid.beta_min,
                           maxiter=config.fit.maxiter, **common)
    return fit_exp(*args, components=int(model.split("-")[1]), seed=seed,
                   **asdict(config.fit), **common)


def _row(window, fit, baseline):
    return {"date": str(window.day), "window_start": _timestamp(window.day, window.start),
            "window_end": _timestamp(window.day, window.start + window.duration),
            "baseline": baseline, "history_events": len(window.history), **window.extra, **fit.row()}


def _fit_windows(windows, models, config, baseline="constant", profiles=None, retain=None):
    if baseline == "seasonal" and profiles is None:
        raise ValueError("seasonal fits require an out-of-day training profile")

    def one(window):
        profile = None if profiles is None else profiles[window.day]
        fits = [_fit(model, window, config, profile) for model in models]
        return [_row(window, fit, baseline) for fit in fits], fits if window is retain else []

    LOG.info("Fitting %s across %s windows (%s baseline)", ", ".join(models), len(windows), baseline)
    if config.n_jobs == 1:
        output = list(map(one, windows))
    else:
        with ThreadPoolExecutor(max_workers=config.n_jobs) as pool:
            output = list(pool.map(one, windows))
    rows = list(chain.from_iterable(item[0] for item in output))
    retained = list(chain.from_iterable(item[1] for item in output))
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=FIT_COLUMNS), retained


def _profiles(days, dates, config):
    training = {day: days[day].times for day in dates}
    return {day: leave_one_out(training, day, config.seasonal_bin_minutes) for day in dates}


def _activity_median(windows):
    active = [window for window in windows if len(window.times)]
    if not active:
        raise ValueError("no windows with events")
    return sorted(active, key=lambda window: len(window.times))[(len(active) - 1) // 2]


def _stats(frame, keys, field="n"):
    return frame.groupby(keys, sort=False)[field].agg(
        median="median", q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75)
    ).reset_index()


def pilot(run):
    config = run.config
    day = date.fromisoformat(str(config.dates.pilot))
    days = _load_days(run, [day])
    windows = _regular_windows([day], days, config)
    fits, _ = _fit_windows(windows, ["Poisson", "Exp-1"], config)
    hawkes = fits[fits.model == "Exp-1"].set_index("window_start")
    poisson = fits[fits.model == "Poisson"].set_index("window_start")
    median_n = float(hawkes.n.median())
    flagged = float(hawkes[FLAGS[:3]].any(axis=1).mean())
    better = float((hawkes.ks < poisson.ks).mean())
    rules = {"median n in (0.2, 0.97)": 0.2 < median_n < 0.97,
             "fewer than 10% flagged windows": flagged < 0.10,
             "Exp-1 lower KS in at least 90% of windows": better >= 0.90}
    failed = [rule for rule, passed in rules.items() if not passed]
    verdict = "NO-GO" if failed else "GO"
    run.json("verdict", {"verdict": verdict, "median_n": median_n, "flagged_fraction": flagged,
                         "lower_ks_fraction": better, "failed": failed})
    run.table("pilot_windows", hawkes.reset_index()[["window_start", "n", "se_n", "ks", "ks_p", *FLAGS]])
    run.table("days", _coverage(days, [day]))
    run.figure("pilot_branching", plots.pilot_plot(fits))
    print(verdict + (f" ({', '.join(failed)})" if failed else ""))
    return run.finish(fits)


def compare(run):
    config = run.config
    dates = _compare_days(config)
    days = _load_days(run, dates)
    windows = _regular_windows(dates, days, config)
    representative = _activity_median(windows)
    models = ["Poisson", "Exp-1", "Exp-2", "Exp-3", "ExpGrid"]
    profiles = _profiles(days, dates, config) if config.baseline == "seasonal" else None
    fits, selected = _fit_windows(windows, models, config, config.baseline, profiles, representative)
    run.details["representative_window"] = _timestamp(representative.day, representative.start)
    reference = fits[fits.model == "Exp-1"].set_index("window_start")
    for metric in ("aic", "bic"):
        fits[f"delta_{metric}"] = fits[metric] - fits.window_start.map(reference[metric])
    min_bic = fits.groupby("window_start").bic.transform("min")
    best = fits.bic.eq(min_bic)
    fits["bic_win"] = best / best.groupby(fits.window_start).transform("sum").clip(lower=1)
    summary = fits.groupby("model", sort=False).bic_win.mean().rename("best_bic_fraction").to_frame()
    for field in ("n", "delta_aic", "delta_bic", "ks"):
        summary = summary.join(_stats(fits, ["model"], field).set_index("model").add_prefix(f"{field}_"))
    eligible = fits.ks_p.notna()
    summary["ks_pass_fraction"] = fits[eligible].assign(passed=fits.ks_p[eligible] >= 0.05).groupby("model").passed.mean()
    run.table("model_comparison", summary.reset_index())
    run.table("days", _coverage(days, dates))
    qq_frames = []
    kernels = []
    lag = np.geomspace(0.001, 300, 500)
    for fit in selected:
        theoretical, observed = qq_data(fit.tau)
        qq_frames.append(pd.DataFrame({"model": fit.model, "theoretical": theoretical, "observed": observed}))
        if fit.model in {"Exp-1", "Exp-3", "ExpGrid"}:
            phi = np.exp(-lag[:, None] * fit.beta) @ fit.alpha
            kernels.append(pd.DataFrame({"model": fit.model, "lag_seconds": lag, "phi": phi}))
    run.figure("F2_rescaled_qq", plots.qq_plot(pd.concat(qq_frames, ignore_index=True)))
    run.figure("F4_branching_by_kernel", plots.branching_plot(fits, config.seed))
    run.figure("F7_kernels", plots.kernel_plot(pd.concat(kernels, ignore_index=True)))
    return run.finish(fits)


def seasonality(run):
    config = run.config
    dates = _compare_days(config)
    days = _load_days(run, dates)
    windows = _regular_windows(dates, days, config)
    profiles = _profiles(days, dates, config)
    models = ["Exp-1", "ExpGrid"]
    constant, _ = _fit_windows(windows, models, config)
    seasonal, _ = _fit_windows(windows, models, config, "seasonal", profiles)
    fits = pd.concat([constant, seasonal], ignore_index=True)
    fits["hour"] = fits.window_start.dt.hour + fits.window_start.dt.minute / 60
    paired = fits.pivot(index=["window_start", "model"], columns="baseline", values="n").reset_index()
    paired["seasonal_minus_constant"] = paired.seasonal - paired.constant
    run.table("paired_branching", paired)
    run.table("daily_profiles", pd.DataFrame([
        {"date": str(day), "bin_start_minute": i * config.seasonal_bin_minutes, "factor": value}
        for day, profile in profiles.items() for i, value in enumerate(profile.rates)]))
    run.figure("F3_intraday_seasonality", plots.seasonality_plot(_stats(fits, ["model", "baseline", "hour"])))
    return run.finish(fits)


def _monthly_dates(run, cached_only=False):
    config = run.config
    setting = config.dates.timeseries
    today = datetime.now(timezone.utc).date()
    end = today.strftime("%Y-%m") if setting.end == "latest" else str(setting.end)
    months = pd.period_range(str(setting.start), end, freq="M")
    run.details["requested_months"] = [str(month) for month in months]
    for month in months:
        last = calendar.monthrange(month.year, month.month)[1]
        first = min(setting.day_of_month, last)
        for number in range(first, last + 1):
            day = date(month.year, month.month, number)
            if day >= today:
                break
            if cached_only:
                if not processed_path(day, config, run.data_root).is_file():
                    continue
            else:
                try:
                    clean_day(day, config, run.data_root)
                except ArchiveUnavailable:
                    continue
            yield day
            break


def timeseries(run, cached_only=False):
    config = run.config
    pieces, counts = [], []
    for day in _monthly_dates(run, cached_only):
        LOG.info("Fitting monthly sample for %s", day)
        days = _load_days(run, [day], cached_only=cached_only)
        windows = _regular_windows([day], days, config)
        fit, _ = _fit_windows(windows, ["Exp-1", "ExpGrid"], config)
        pieces.append(fit)
        counts.append(_coverage(days, [day]))
    if not pieces:
        raise ValueError("no Binance archives found in the requested month range")
    fits = pd.concat(pieces, ignore_index=True)
    totals = pd.concat(counts, ignore_index=True)
    stats = _stats(fits, ["date", "model"])
    stats["date"] = pd.to_datetime(stats.date)
    observed = set(stats.date.dt.to_period("M").astype(str))
    run.details["missing_months"] = [m for m in run.details["requested_months"] if m not in observed]
    run.table("daily_branching", stats.merge(totals.assign(date=pd.to_datetime(totals.date)), on="date"))
    resolutions = set(totals.resolution_us)
    run.figure("F5a_monthly_branching", plots.timeseries_plot(
        stats, run.details["requested_months"],
        mark_spot_precision=config.market == "spot" and {1, 1000}.issubset(resolutions)))
    return run.finish(fits)


def _minute_prices(frame, day):
    # The label is the right edge of a minute. The close is available at that edge.
    bucket = (frame.ts_us.to_numpy() - day_start_us(day)) // (60 * US_PER_SECOND) + 1
    index = _timestamp(day) + pd.to_timedelta(bucket * 60, unit="s")
    return pd.Series(frame.price.to_numpy(), index=index).groupby(level=0).last()


def _shocks(closes, config, events_path):
    options = config.shocks
    returns = np.log(closes).diff().dropna()
    cutoff = float(returns.abs().quantile(options.quantile))
    width = pd.Timedelta(minutes=options.half_width_minutes)
    separation = pd.Timedelta(minutes=options.min_separation_minutes)

    def complete(stamp):
        prices = closes.loc[stamp - width:stamp + width]
        expected = pd.date_range(stamp - width, stamp + width, freq="min")
        return prices.reindex(expected).notna().all()

    selected = []
    for stamp, value in returns[returns.abs() > cutoff].sort_values(
            key=lambda x: x.abs(), ascending=False, kind="stable").items():
        if complete(stamp) and all(abs(stamp - event[0]) >= separation for event in selected):
            selected.append((stamp, "price shock", float(value)))
    skipped = []
    if events_path is not None:
        scheduled = yaml.safe_load(Path(events_path).read_text()) or []
        if not isinstance(scheduled, list):
            raise ValueError("scheduled events YAML must contain a list of timestamp/label mappings")
        for event in scheduled:
            stamp = pd.Timestamp(event["timestamp"])
            if stamp.tzinfo is None:
                raise ValueError(f"scheduled event {stamp} needs an explicit timezone")
            stamp = stamp.tz_convert("UTC")
            if complete(stamp.floor("min")):
                selected.append((stamp, str(event["label"]), float(returns.get(stamp, np.nan))))
            else:
                skipped.append(str(stamp))
    return sorted(selected), cutoff, skipped


def shocks(run, events_path):
    config = run.config
    options = config.shocks
    dates = _compare_days(config)
    source = [load_day(day, config, run.data_root, with_prices=True) for day in dates]
    closes = pd.concat([_minute_prices(raw, day) for (_, raw), day in zip(source, dates)]).asfreq("min")
    events, cutoff, skipped = _shocks(closes, config, events_path)
    run.details.update(shock_abs_log_return_cutoff=cutoff if np.isfinite(cutoff) else None,
                       incomplete_scheduled_events=skipped)
    origin = dates[0]
    times = np.concatenate([loaded.times + (loaded.day - origin).days * SECONDS_PER_DAY
                            for loaded, _ in source])
    del source
    windows = []
    for ordinal, (stamp, label, value) in enumerate(events):
        seconds = (stamp - _timestamp(origin)).total_seconds()
        for offset in range(-options.half_width_minutes, options.half_width_minutes,
                            options.window_minutes):
            start = seconds + offset * 60
            duration = options.window_minutes * 60
            event_times, history = window_events(times, start, duration, config.history_seconds)
            day_index, day_start = divmod(start, SECONDS_PER_DAY)
            windows.append(Window(origin + timedelta(days=int(day_index)), day_start, duration,
                                  event_times, history, {"event_id": ordinal, "shock_time": stamp,
                                      "shock_label": label, "relative_minute": offset,
                                      "shock_log_return": value}))
    fits, _ = _fit_windows(windows, ["Exp-1"], config)
    if fits.empty:
        stats = pd.DataFrame(columns=["relative_minute", "metric", "median", "q25", "q75"])
    else:
        fits["rate"] = fits.events / fits.duration_seconds
        melted = fits.melt(id_vars="relative_minute", value_vars=["mu", "n", "rate"],
                           var_name="metric")
        stats = _stats(melted, ["relative_minute", "metric"], "value")
    run.table("event_study", stats)
    run.table("events", pd.DataFrame(events, columns=["timestamp", "label", "log_return"]))
    run.figure("F5b_shocks", plots.shocks_plot(stats))
    return run.finish(fits)


def _realized_variance(raw, day):
    minute = (raw.ts_us.to_numpy() - day_start_us(day)) // (60 * US_PER_SECOND)
    price = np.log(raw.price.to_numpy())
    squared = np.diff(price, prepend=price[0])**2
    within = np.r_[False, np.diff(minute) == 0]
    return np.bincount(minute[within], weights=squared[within], minlength=1440)


def _forecast_scores(predictions, methods, lag, baselines, *, test=True):
    valid = np.isfinite(predictions[["actual", *methods]]).all(axis=1)
    complete = predictions.loc[valid]
    actual = complete.actual.to_numpy(dtype=float)
    rows = []
    for method in methods:
        metrics = count_metrics(actual, complete[method].to_numpy()) if len(actual) else {
            key: np.nan for key in ("mae", "rmse", "log_rmse", "poisson_deviance")}
        rows.append({"model": method, "observations": len(complete),
                     "unavailable_predictions": int(predictions[method].isna().sum()), **metrics})
    scores = pd.DataFrame(rows)
    reference = scores.loc[scores.model == baselines[0], "rmse"].iloc[0]
    scores["relative_rmse"] = scores.rmse / reference if reference > 0 else np.nan
    scores["dm_p"] = np.nan
    scores["dm_statistic"] = np.nan
    scores["dm_reference"] = None
    if test and len(complete):
        best = scores[scores.model.isin(baselines)].sort_values("rmse", kind="stable").iloc[0].model
        errors = (actual - complete[best].to_numpy())**2
        for method in methods:
            if method not in baselines:
                d = (actual - complete[method].to_numpy())**2 - errors
                statistic, p = dm_test(d, lag)
                scores.loc[scores.model == method, ["dm_statistic", "dm_p", "dm_reference"]] = (
                    statistic, p, best)
    return scores


def _rv_scores(predictions, methods):
    # The chronological first half estimates each two-parameter regression.
    sample = predictions.dropna(subset=["realized_variance", *methods]).sort_values("origin")
    train, test = sample.iloc[:len(sample) // 2], sample.iloc[len(sample) // 2:]
    positive = train.realized_variance[train.realized_variance > 0]
    if len(train) < 2 or not len(positive):
        return pd.DataFrame(columns=["model", "observations", "log_rv_rmse"])
    floor = positive.min() / 2
    log_train = np.log(train.realized_variance.clip(lower=floor))
    log_test = np.log(test.realized_variance.clip(lower=floor))
    rows = []
    for method in methods:
        design = np.column_stack((np.ones(len(train)), np.log1p(train[method])))
        coefficients = np.linalg.lstsq(design, log_train, rcond=None)[0]
        prediction = coefficients[0] + coefficients[1] * np.log1p(test[method])
        rows.append({"model": method, "observations": len(test),
                     "log_rv_rmse": np.sqrt(np.mean((log_test - prediction)**2))})
    return pd.DataFrame(rows)


def _forecast_training(run, models):
    config = run.config
    dates = _compare_days(config)
    days = _load_days(run, dates)
    windows = _regular_windows(dates, days, config)
    fits, _ = _fit_windows(windows, models, config)
    training = {start: rows.set_index("model") for start, rows in fits.groupby("window_start")}
    return dates, days, fits, training


def _count_predictions(run, dates, days, training, models, horizon, *,
                       realized_variance=False, short_study=False):
    config = run.config
    width = config.window_minutes * 60
    blocks = []
    persistence = "Previous minute" if horizon == 60 else "Persistence"
    half_lives = {"EWMA": config.forecast.ewma_halflife_minutes * 60 / horizon}
    if short_study:
        half_lives["EWMA (5 bins)"] = 5.0
    baselines = [persistence, *half_lives, "Poisson"]
    previous_ewma = {}
    previous_day = None
    for day in dates:
        times = adjacent_times(day, days, max(config.history_seconds, horizon))
        boundaries = np.arange(0, SECONDS_PER_DAY + 1, horizon)
        counts = np.diff(times.searchsorted(boundaries, side="right"))
        last_n = (times.searchsorted(0, side="right") - times.searchsorted(-horizon, side="right"))
        base_counts = np.r_[last_n, counts[:-1]]
        smoothed = {}
        for name, half_life in half_lives.items():
            # A contiguous previous day already supplied the last observed bin.
            if previous_day == day - timedelta(days=1):
                initial = np.r_[previous_ewma[name], base_counts[1:]]
            else:
                initial = base_counts
            smoothed[name] = ewma_counts(initial, half_life)
            previous_ewma[name] = ewma_counts([smoothed[name][-1], counts[-1]], half_life)[-1]
        previous_day = day
        rv = None
        if realized_variance:
            _, raw = load_day(day, config, run.data_root, with_prices=True)
            rv = _realized_variance(raw, day)
        for start in range(0, SECONDS_PER_DAY, width):
            trained = training.get(_timestamp(day, start - width))
            if trained is None:
                continue
            ix = slice(start // horizon, (start + width) // horizon)
            origins = boundaries[:-1][ix]
            block = pd.DataFrame({"origin": _timestamp(day) + pd.to_timedelta(origins, unit="s"),
                                  "training_window": _timestamp(day, start - width),
                                  "actual": counts[ix], persistence: base_counts[ix],
                                  **{name: values[ix] for name, values in smoothed.items()},
                                  "Poisson": trained.loc["Poisson", "mu"] * horizon})
            if rv is not None:
                block["realized_variance"] = rv[ix]
            for model in models[1:]:
                row = trained.loc[model]
                alpha, beta = np.asarray(row.alpha), np.asarray(row.beta)
                train_start = start - width
                oldest = train_start - config.history_seconds
                if oldest < -max(config.history_seconds, horizon):
                    extended = adjacent_times(day, days, abs(oldest))
                else:
                    extended = times
                states = state_at_boundaries(extended[extended.searchsorted(oldest):], origins, beta)
                coefficient = count_transition(alpha, beta, row.mu, horizon)
                with np.errstate(over="ignore", invalid="ignore"):
                    forecast_count = states @ (alpha * coefficient[:-1]) + coefficient[-1]
                block[model] = np.where(np.isfinite(forecast_count), np.maximum(forecast_count, 0), np.nan)
            blocks.append(block)
    methods = [*baselines, *models[1:]]
    predictions = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame(columns=[
        "origin", "training_window", "actual", *methods, *(["realized_variance"] if realized_variance else [])])
    return predictions, methods, baselines


def forecast(run, realized_variance=False):
    config = run.config
    horizon = config.forecast.horizon_seconds
    if realized_variance and horizon != 60:
        raise ValueError("the realized-variance experiment requires a 60-second horizon")
    models = ["Poisson", "Exp-1", "Exp-2"]
    dates, days, fits, training = _forecast_training(run, models)
    predictions, methods, baselines = _count_predictions(
        run, dates, days, training, models, horizon, realized_variance=realized_variance)
    scores = _forecast_scores(predictions, methods, config.forecast.dm_lag, baselines)
    run.table("predictions", predictions, csv=False)
    run.table("metrics", scores)
    if realized_variance:
        run.table("realized_variance", _rv_scores(predictions, methods))
    run.figure("F6_forecast", plots.forecast_plot(scores, horizon))
    return run.finish(fits)


def forecast_short(run):
    horizons = (1, 2, 3, 4, 5)
    models = ["Poisson", "Exp-1", "Exp-2", "Exp-3", "ExpGrid"]
    dates, days, fits, training = _forecast_training(run, models)
    converged = fits.groupby("window_start").optimizer_failure.any()
    clean_windows = converged.index[~converged]
    scores, clean_scores, daily_scores = [], [], []
    for horizon in horizons:
        LOG.info("Scoring %s-second non-overlapping forecasts", horizon)
        predictions, methods, baselines = _count_predictions(
            run, dates, days, training, models, horizon, short_study=True)
        run.table(f"predictions_{horizon}s", predictions, csv=False)

        def score(frame):
            return _forecast_scores(frame, methods, 0, baselines, test=False).assign(
                horizon_seconds=horizon)

        scores.append(score(predictions))
        clean_scores.append(score(predictions[predictions.training_window.isin(clean_windows)]))
        if not predictions.empty:
            for day, rows in predictions.groupby(predictions.origin.dt.date):
                daily_scores.append(score(rows).assign(date=str(day)))

    all_scores = pd.concat(scores, ignore_index=True)
    run.table("metrics", all_scores)
    run.table("metrics_converged", pd.concat(clean_scores, ignore_index=True))
    if daily_scores:
        run.table("metrics_by_day", pd.concat(daily_scores, ignore_index=True))
    run.details.update(horizons_seconds=horizons, interval="non-overlapping",
                       ewma_minutes=run.config.forecast.ewma_halflife_minutes, fast_ewma_bins=5)
    run.figure("short_horizon_forecast", plots.short_forecast_plot(
        all_scores, run.config.forecast.ewma_halflife_minutes))
    return run.finish(fits)


def robustness(run):
    config = run.config
    candidates = _compare_days(config)
    activity = [(day, len(load_day(day, config, run.data_root).times)) for day in candidates]
    median_events = np.median([count for _, count in activity])
    dates = sorted(day for day, _ in sorted(activity, key=lambda row: abs(row[1] - median_events))[:2])
    run.details["representative_dates"] = [str(day) for day in dates]
    settings = [
        ("tie_mode", mode, replace(config, tie_mode=mode), "all")
        for mode in ("collapse_taker", "jitter_all", "drop_dupes")
    ] + [
        ("seed", config.seed + offset, replace(config, seed=config.seed + offset), "all")
        for offset in range(5)
    ] + [
        ("window_minutes", length, replace(config, window_minutes=length), "all")
        for length in (10, 30, 60)
    ] + [
        ("history_seconds", history, replace(config, history_seconds=history), "all")
        for history in (0, 300)
    ] + [("side", side, config, side) for side in ("all", "buys", "sells")]
    parts = []
    exp3_parts = []
    day_tables = []
    cache = {}
    exp3_cache = {}
    for name, value, modified, side in settings:
        key = modified, side
        fit_config = replace(modified, seed=config.seed)
        if key not in cache:
            days = _load_days(run, dates, side, modified)
            windows = _regular_windows(dates, days, modified)
            cache[key] = (_fit_windows(windows, ["Exp-1"], fit_config)[0], _coverage(days, dates))
            if name in {"tie_mode", "seed"}:
                exp3_cache[key] = _fit_windows(windows, ["Exp-3"], fit_config)[0]
        frame, coverage = cache[key]
        parts.append(frame.assign(setting=name, value=str(value)))
        day_tables.append(coverage.assign(setting=name, value=str(value)))
        if name in {"tie_mode", "seed"}:
            exp3_parts.append(exp3_cache[key].assign(setting=name, value=str(value)))
    fits = pd.concat(parts, ignore_index=True)
    run.table("robustness", _stats(fits, ["setting", "value"]))
    run.table("days", pd.concat(day_tables, ignore_index=True))
    exp3 = pd.concat(exp3_parts, ignore_index=True)
    components = _component_rows(exp3)
    run.table("exp3_components", components)
    run.table("exp3_component_summary", _component_summary(components))
    return run.finish(pd.concat([fits, exp3], ignore_index=True))


def _component_rows(fits):
    columns = ["window_start", "setting", "value", "optimizer_failure", "at_bound"]
    pieces = []
    for index in range(3):
        beta = fits.beta.str[index]
        pieces.append(fits[columns].assign(component=index + 1, decay_ms=1000 / beta,
                                           mass=fits.alpha.str[index] / beta))
    return pd.concat(pieces, ignore_index=True)


def _component_summary(rows):
    keys = ["setting", "value", "component"]
    parts = []
    for setting, data in rows.groupby("setting", sort=False):
        bad = data.groupby("window_start")[["optimizer_failure", "at_bound"]].any().any(axis=1)
        for sample, selected in (("all", data), ("matched_converged", data[data.window_start.isin(bad.index[~bad])])):
            if not selected.empty:
                decay = _stats(selected, keys, "decay_ms").set_index(keys).add_prefix("decay_ms_")
                mass = _stats(selected, keys, "mass").set_index(keys).add_prefix("mass_")
                windows = selected.groupby(keys).size().rename("windows")
                parts.append(decay.join(mass).join(windows).reset_index().assign(sample=sample))
    return pd.concat(parts, ignore_index=True)


def figure_burst(run):
    config = run.config
    day = date.fromisoformat(str(config.dates.pilot))
    comparison = latest_run(run.path.parent.parent, "compare")
    previous = latest_run(run.path.parent.parent, "pilot")
    stamp = None
    if comparison is not None:
        prior_meta = json.loads((comparison / "metadata.json").read_text())
        previous_config = prior_meta["config"].copy()
        previous_config["n_jobs"] = config.n_jobs
        if previous_config == asdict(config):
            stamp = pd.Timestamp(prior_meta["representative_window"])
            day = stamp.date()
            previous = comparison
    days = _load_days(run, [day])
    windows = _regular_windows([day], days, config)
    window = _activity_median(windows)
    profile = None
    if stamp is not None:
        window = next(w for w in windows if _timestamp(w.day, w.start) == stamp)
        if config.baseline == "seasonal":
            dates = _compare_days(config)
            training = _load_days(run, dates)
            profile = _profiles(training, dates, config)[day]
    baseline = "seasonal" if profile is not None else "constant"
    hawkes = _fit("Exp-1", window, config, profile)
    poisson = _fit("Poisson", window, config)
    edges = np.arange(0, window.duration + 1, 20)
    block = int(np.argmax(np.diff(window.times.searchsorted(edges, side="right"))))
    start = 20 * block
    events, _ = window_events(window.times, start, 20, 0)
    grid = start + np.arange(20001) / 1000
    observed = intensity_grid(window.times, grid, hawkes.mu, hawkes.alpha,
                              np.array(hawkes.beta), window.history)
    if profile is not None:
        observed += hawkes.mu * (profile.at(window.start + grid) - 1)
    run.figure("F1_burst", plots.burst_plot(pd.DataFrame({"second": events}),
               pd.DataFrame({"second": grid - start, "hawkes": observed, "poisson": poisson.mu})))
    warmup = min(config.history_seconds, 300) if hawkes.n < 1 else 0
    try:
        simulated, labels = cluster_exp(hawkes.mu, hawkes.alpha, hawkes.beta, warmup + 20,
                                        config.seed, max_events=2_000_000)
    except OverflowError as exc:
        run.details["simulation_omitted"] = str(exc)
        LOG.warning("%s", exc)
    else:
        sim_grid = warmup + np.arange(20001) / 1000
        sim_intensity = intensity_grid(simulated, sim_grid, hawkes.mu, hawkes.alpha,
                                       np.array(hawkes.beta))
        keep = simulated > warmup
        run.figure("F1_simulated_burst", plots.burst_plot(
            pd.DataFrame({"second": simulated[keep] - warmup, "immigrant": labels[keep]}),
            pd.DataFrame({"second": sim_grid - warmup, "hawkes": sim_intensity, "poisson": poisson.mu}),
            simulated=True))
    run.details.update(window=str(_timestamp(day, window.start)), burst_start_seconds=start,
                       prior_run=previous.name if previous else None)
    return run.finish(pd.DataFrame([_row(window, poisson, "constant"), _row(window, hawkes, baseline)]))


def latest_run(results, experiment):
    paths = [p.parent for p in (Path(results) / experiment).glob("*/metadata.json")]
    return max(paths, default=None)
