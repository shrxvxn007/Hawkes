"""Slide-ready figures built from experiment DataFrames."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#4E5563"]
plt.rcParams.update({"font.size": 14, "axes.labelsize": 15, "axes.titlesize": 18,
                     "legend.fontsize": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.2,
                     "figure.constrained_layout.use": True, "svg.fonttype": "none"})


def pilot_plot(fits):
    fig, ax = plt.subplots(figsize=(11, 5))
    data = fits[fits.model == "Exp-1"].sort_values("window_start")
    ax.plot(data.window_start, data.n, "o-", color=PALETTE[0], label="Exp-1")
    good = np.isfinite(data.se_n)
    ax.errorbar(data.window_start[good], data.n[good], yerr=data.se_n[good],
                fmt="none", color=PALETTE[0], alpha=0.4, label="±1 standard error")
    ax.axhline(1, color=PALETTE[4], linestyle="--", label="Critical threshold")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set(xlabel="Window start (UTC)", ylabel="Branching ratio n", title="Pilot day")
    ax.legend()
    return fig


def burst_plot(raster, intensity, simulated=False):
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 3]})
    if "immigrant" in raster:
        for label, mask, color in (("Immigrant", raster.immigrant, PALETTE[0]),
                                   ("Offspring", ~raster.immigrant, PALETTE[1])):
            ax.eventplot(raster.second[mask], color=color, label=label, alpha=0.75)
        ax.legend(loc="upper right")
    else:
        ax.eventplot(raster.second, color=PALETTE[0], alpha=0.4)
    ax.set(yticks=[], title="Simulated Hawkes burst" if simulated else "BTCUSDT trade burst")
    bx.plot(intensity.second, intensity.hawkes, color=PALETTE[0], lw=1, label="Exp-1 intensity")
    bx.axhline(intensity.poisson.iloc[0], color=PALETTE[1], linestyle="--", label="Poisson rate")
    bx.set(xlabel="Seconds into slice", ylabel="Events per second", xlim=(0, 20))
    bx.legend()
    return fig


def qq_plot(points):
    fig, ax = plt.subplots(figsize=(8, 7))
    finite = points[(points.theoretical > 0) & (points.observed > 0)]
    limits = [finite[["theoretical", "observed"]].min().min(),
              finite[["theoretical", "observed"]].max().max()]
    if np.isfinite(limits).all() and limits[0] < limits[1]:
        ax.plot(limits, limits, "--", color="0.5", label="Exp(1) reference")
    for color, (model, rows) in zip(PALETTE, finite.groupby("model", sort=False)):
        ax.plot(rows.theoretical, rows.observed, label=model, lw=1.6, color=color)
    ax.set(xscale="log", yscale="log", xlabel="Exp(1) quantiles",
           ylabel="Rescaled inter-arrival quantiles", title="Time-rescaling QQ plot")
    ax.legend()
    return fig


def _bands(ax, rows, x, label, color):
    rows = rows.sort_values(x)
    ax.plot(rows[x], rows["median"], label=label, color=color, marker="o", markersize=3)
    ax.fill_between(rows[x], rows.q25, rows.q75, color=color, alpha=0.18)


def seasonality_plot(stats):
    models = stats.model.unique()
    fig, axes = plt.subplots(1, len(models), figsize=(12, 5), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        for color, (baseline, rows) in zip(PALETTE, stats[stats.model == model].groupby("baseline")):
            _bands(ax, rows, "hour", baseline.capitalize(), color)
        ax.set(xlabel="Hour of day (UTC)", title=model, xticks=np.arange(0, 25, 4))
        ax.legend()
    axes[0, 0].set_ylabel("Branching ratio n")
    return fig


def branching_plot(fits, seed):
    groups = list(fits[fits.model != "Poisson"].groupby("model", sort=False))
    fig, ax = plt.subplots(figsize=(8, 5))
    values = [rows.n.dropna().to_numpy() for _, rows in groups]
    box = ax.boxplot(values, patch_artist=True, showfliers=False)
    rng = np.random.default_rng(seed)
    for pos, (color, patch, vals) in enumerate(zip(PALETTE, box["boxes"], values), start=1):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        ax.scatter(pos + rng.uniform(-0.13, 0.13, len(vals)), vals, s=10, alpha=0.35, color=color)
    ax.set(xticks=range(1, len(groups) + 1), xticklabels=[name for name, _ in groups],
           ylabel="Branching ratio n", title="Sensitivity to kernel choice")
    ax.axhline(1, color="0.5", linestyle="--")
    return fig


def timeseries_plot(stats, requested_months=None, *, mark_spot_precision=False):
    fig, ax = plt.subplots(figsize=(11, 5))
    for color, (model, rows) in zip(PALETTE, stats.groupby("model", sort=False)):
        if requested_months is not None:
            months = pd.PeriodIndex(requested_months, freq="M")
            rows = rows.set_index(rows.date.dt.to_period("M")).reindex(months)
            rows["date"] = rows.date.fillna(pd.Series(months.to_timestamp() + pd.Timedelta(days=14),
                                                       index=months))
        _bands(ax, rows, "date", model, color)
    ax.axhline(1, color="0.5", lw=1, ls="--", label="n = 1")
    if mark_spot_precision:
        ax.axvline(pd.Timestamp("2025-01-01"), color="0.55", lw=1, ls=":",
                   label="Spot switches to µs timestamps")
    ax.set(xlabel="Sample date (UTC)", ylabel="Branching ratio n", title="BTCUSDT monthly sampling")
    ax.legend()
    return fig


def shocks_plot(stats):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharex=True)
    labels = {"mu": "Background events/s", "n": "Branching ratio n", "rate": "Total events/s"}
    for ax, (metric, label), color in zip(axes, labels.items(), PALETTE):
        rows = stats[stats.metric == metric]
        if rows.empty:
            ax.text(0.5, 0.5, "No eligible events", transform=ax.transAxes, ha="center")
        else:
            _bands(ax, rows, "relative_minute", label, color)
        ax.axvline(0, color="0.5", linestyle="--")
        ax.set(xlabel="Minutes from shock", ylabel=label)
    return fig


def forecast_plot(scores, horizon=60):
    fig, ax = plt.subplots(figsize=(10, 6))
    ratios = scores.relative_rmse
    bars = ax.bar(scores.model, ratios, color=[PALETTE[i % len(PALETTE)] for i in range(len(scores))])
    for bar, row in zip(bars, scores.itertuples()):
        if row.model.startswith("Exp-") and np.isfinite(row.relative_rmse):
            note = f"p={row.dm_p:.3g}" if np.isfinite(row.dm_p) else "p unavailable"
            ax.annotate(note, (bar.get_x() + bar.get_width() / 2, row.relative_rmse),
                        xytext=(0, 5), textcoords="offset points", ha="center", fontsize=12)
    ax.axhline(1, color="0.5", linestyle="--")
    ax.margins(y=0.15)
    ax.tick_params(axis="x", labelrotation=15)
    reference = "previous minute" if horizon == 60 else "previous bin"
    ax.set(ylabel=f"RMSE / {reference} RMSE", title=f"Next {horizon}-second trade counts")
    return fig


def short_forecast_plot(scores, ewma_minutes=5):
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    baselines = {"Persistence", "EWMA", "EWMA (5 bins)", "Poisson"}
    colors = iter(PALETTE[:4])
    for model, rows in scores.groupby("model", sort=False):
        if model == "Persistence":
            continue
        baseline = model in baselines
        label = f"EWMA ({ewma_minutes:g} min)" if model == "EWMA" else model
        style = {"EWMA": ":", "EWMA (5 bins)": "--", "Poisson": "-."}.get(model, "-")
        ax.plot(rows.horizon_seconds, rows.relative_rmse, style, marker=None if baseline else "o",
                color="#4E5563" if baseline else next(colors), label=label)
    ax.axhline(1, color="0.55", lw=1, label="Persistence")
    ax.set(xlabel="Forecast horizon (seconds)", ylabel="RMSE / persistence RMSE",
           xticks=sorted(scores.horizon_seconds.unique()), title="Short-horizon BTCUSDT trade counts")
    fig.legend(loc="outside lower center", ncols=4, frameon=False)
    return fig


def kernel_plot(kernels):
    fig, ax = plt.subplots(figsize=(9, 6))
    for color, (model, rows) in zip(PALETTE, kernels.groupby("model", sort=False)):
        finite = rows[rows.phi > 0]
        ax.plot(finite.lag_seconds, finite.phi, label=model, color=color)
    ax.set(xscale="log", yscale="log", xlabel="Lag (seconds)",
           ylabel="Kernel φ(u) (events/s per event)", title="Fitted excitation kernels")
    ax.legend()
    return fig
