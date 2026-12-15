"""Build a Markdown report from completed experiment runs."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .experiments import FLAGS, latest_run

EXPERIMENTS = ("pilot", "compare", "seasonality", "timeseries", "shocks",
               "forecast", "forecast-short", "robustness", "figure-burst")


def _format(value):
    if pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:.4g}"
    return str(value).replace("|", r"\|")


def _table(frame):
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    separator = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    rows = ["| " + " | ".join(map(_format, row)) + " |"
            for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *rows])


def generate(results_root):
    root = Path(results_root)
    root.mkdir(parents=True, exist_ok=True)
    runs = {name: latest_run(root, name) for name in EXPERIMENTS}
    lines = ["# BTCUSDT trade arrivals", ""]
    flags, figures, missing = [], [], []
    for name, path in runs.items():
        if path is None:
            missing.append(name)
            continue
        metadata = json.loads((path / "metadata.json").read_text())
        config = metadata["config"]
        relative = path.relative_to(root)
        fits = pd.read_parquet(path / "fits.parquet")
        lines.extend([f"## {name.replace('-', ' ').capitalize()}", "",
                      f"Run [{path.name}]({relative}/metadata.json). "
                      f"{config['market']} {config['symbol']}, {len(fits):,} fits.", ""])
        if not fits.empty:
            for model, rows in fits.groupby("model", sort=False):
                ks = rows.ks_p.dropna()
                flags.append({"Experiment": name, "Model": model,
                              "Any flag": rows[FLAGS].any(axis=1).mean(),
                              **{flag: rows[flag].mean() for flag in FLAGS},
                              "KS pass fraction": (ks >= 0.05).mean()})
        if name == "pilot":
            pilot = json.loads((path / "verdict.json").read_text())
            outcome = f"**{pilot['verdict']}**"
            if pilot["failed"]:
                outcome += ". Criteria failed for " + ", ".join(pilot["failed"])
            lines.extend([outcome + ".", "",
                          _table(pd.DataFrame([{"Median n": pilot["median_n"],
                                               "Flagged fraction": pilot["flagged_fraction"],
                                               "Lower Exp-1 KS fraction": pilot["lower_ks_fraction"]}])), ""])
        elif name == "compare":
            summary = pd.read_parquet(path / "model_comparison.parquet")
            lines.extend([_table(summary[["model", "n_median", "n_q25", "n_q75", "delta_aic_median",
                                          "delta_bic_median", "best_bic_fraction", "ks_pass_fraction"]]), ""])
            if "grid_zero_weights" in fits:
                grid = fits[fits.model == "ExpGrid"]
                lines.extend([f"The median ExpGrid fit used {len(grid.beta.iloc[0]) - grid.grid_zero_weights.median():g} "
                              "active grid weights. We report the fixed-decay grid endpoint mass "
                              "separately from fitted decay boundary flags.", ""])
        elif name == "seasonality":
            paired = pd.read_parquet(path / "paired_branching.parquet")
            summary = paired.groupby("model")[["constant", "seasonal", "seasonal_minus_constant"]].median()
            lines.extend([_table(summary.reset_index()), ""])
        elif name == "timeseries":
            daily = pd.read_parquet(path / "daily_branching.parquet")
            first, last = daily.date.min().date(), daily.date.max().date()
            lines.extend([f"Sample dates from {first} through {last} ({daily.date.nunique():,} total).", "",
                          _table(daily.groupby("model", as_index=False)["median"].agg(
                              min_daily_median="min", max_daily_median="max",
                              median_of_daily_medians="median")), ""])
            if first == last:
                lines.extend(["This run covers one month and cannot establish a time trend.", ""])
            if metadata.get("missing_months"):
                lines.extend(["Months without a sampled archive in this run were " +
                              ", ".join(metadata["missing_months"]) + ".", ""])
        elif name == "shocks":
            events = pd.read_parquet(path / "events.parquet")
            lines.extend([f"The event study includes {len(events):,} eligible events.", ""])
            if not fits.empty:
                metrics = (fits.assign(period=np.where(fits.relative_minute < 0, "Before", "After"))
                           .groupby("period")[["mu", "n", "rate"]].median().reindex(["Before", "After"]))
                lines.extend([_table(metrics.reset_index()), ""])
        elif name == "forecast":
            scores = pd.read_parquet(path / "metrics.parquet")
            lines.extend([_table(scores[["model", "observations", "unavailable_predictions", "mae",
                                         "rmse", "log_rmse", "poisson_deviance", "relative_rmse",
                                         "dm_reference", "dm_p"]]), ""])
            ranked = scores.dropna(subset=["rmse"]).sort_values("rmse", kind="stable")
            if len(ranked):
                winner = ranked.iloc[0]
                lines.extend([f"Lowest test RMSE was **{winner.model}**.", ""])
                ewma = ranked.loc[ranked.model == "EWMA", "rmse"].iloc[0]
                for row in ranked[ranked.model.str.startswith("Exp-")].itertuples():
                    if row.rmse < ewma:
                        relation = "lower"
                    elif row.rmse > ewma:
                        relation = "higher"
                    else:
                        relation = "equal"
                    change = abs(row.rmse / ewma - 1) if ewma > 0 else np.nan
                    detail = f" ({change:.1%} difference)" if np.isfinite(change) else ""
                    lines.extend([f"{row.model} had {relation} test RMSE relative to EWMA{detail}.", ""])
        elif name == "forecast-short":
            scores = pd.read_parquet(path / "metrics.parquet")
            winners = (scores.dropna(subset=["rmse"]).sort_values("rmse", kind="stable")
                       .drop_duplicates("horizon_seconds").sort_values("horizon_seconds"))
            links = [f"[All models and metrics]({relative}/metrics.csv)",
                     f"[Convergence subset]({relative}/metrics_converged.csv)"]
            if (path / "metrics_by_day.csv").is_file():
                links.append(f"[Daily scores]({relative}/metrics_by_day.csv)")
            lines.extend([_table(winners[["horizon_seconds", "model", "observations", "rmse",
                                           "relative_rmse"]]), "", " · ".join(links), ""])
        elif name == "robustness":
            summary = pd.read_parquet(path / "robustness.parquet")
            lines.extend([_table(summary), ""])
            components = path / "exp3_component_summary.parquet"
            if components.is_file():
                rows = pd.read_parquet(components).query("component == 1 and setting == 'tie_mode'")
                lines.extend(["### Fastest Exp-3 component", "",
                              _table(rows[["value", "sample", "windows", "decay_ms_median",
                                           "mass_median"]]), ""])
        for figure in sorted(path.glob("*.png")):
            stem = figure.stem.replace("_", " ")
            svg = figure.with_suffix(".svg")
            figures.append(f"- {stem} [{figure.suffix[1:].upper()}]({figure.relative_to(root)}) "
                           f"[SVG]({svg.relative_to(root)})")
    if missing:
        lines.extend(["## Pending runs", "", ", ".join(missing) + ".", ""])
    if flags:
        lines.extend(["## Fit diagnostics", "", _table(pd.DataFrame(flags)), "",
                      "The ExpGrid bound rate in older runs counted zero weights. Updated fits "
                      "reserve the flag for estimated decay rates and report grid sparsity separately.", "",
                      "KS p-values are nominal after fitting on the same events. The QQ plot "
                      "and KS statistic show marginal fit. Residual dependence can remain.", "",
                      "A stationary interpretation of n requires n below unity. Nonstationarity, "
                      "time-of-day effects, tie handling, short windows and kernel choice all "
                      "affect the estimated branching ratio.", ""])
    lines.extend(["## Figures", "", *(figures or ["No completed figures."]), ""])
    output = root / "summary.md"
    temporary = root / ".summary.md.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(output)
    return output
