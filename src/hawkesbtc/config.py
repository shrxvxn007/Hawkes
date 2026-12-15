"""Read a frozen experiment configuration, with validated YAML overrides."""
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
import re

import pandas as pd
import yaml


@dataclass(frozen=True)
class CompareDates:
    start: str = "2024-03-04"
    end: str = "2024-03-10"


@dataclass(frozen=True)
class TimeseriesDates:
    start: str = "2021-01"
    end: str = "latest"
    day_of_month: int = 15


@dataclass(frozen=True)
class Dates:
    pilot: str = "2024-03-06"
    compare: CompareDates = field(default_factory=CompareDates)
    timeseries: TimeseriesDates = field(default_factory=TimeseriesDates)


@dataclass(frozen=True)
class FitOptions:
    n_restarts: int = 8
    maxiter: int = 2000
    beta_max: float = 10000.0


@dataclass(frozen=True)
class GridOptions:
    K: int = 12
    beta_max: float = 1000.0
    beta_min: float = 0.0033333


@dataclass(frozen=True)
class ShockOptions:
    quantile: float = 0.999
    min_separation_minutes: int = 120
    half_width_minutes: int = 60
    window_minutes: int = 5


@dataclass(frozen=True)
class ForecastOptions:
    horizon_seconds: int = 60
    ewma_halflife_minutes: float = 5
    dm_lag: int = 5


@dataclass(frozen=True)
class Config:
    seed: int = 20261122
    market: str = "spot"
    symbol: str = "BTCUSDT"
    dates: Dates = field(default_factory=Dates)
    tie_mode: str = "collapse_taker"
    window_minutes: int = 30
    history_seconds: int = 300
    baseline: str = "constant"
    seasonal_bin_minutes: int = 5
    fit: FitOptions = field(default_factory=FitOptions)
    expgrid: GridOptions = field(default_factory=GridOptions)
    shocks: ShockOptions = field(default_factory=ShockOptions)
    forecast: ForecastOptions = field(default_factory=ForecastOptions)
    n_jobs: int = 1

    def __post_init__(self):
        if self.market not in {"spot", "futures_um"} or not re.fullmatch("[A-Z0-9]+", self.symbol):
            raise ValueError("market must be spot or futures_um and symbol uppercase alphanumeric")
        if self.tie_mode not in {"collapse_taker", "jitter_all", "drop_dupes"}:
            raise ValueError("unrecognized tie_mode")
        if self.baseline not in {"constant", "seasonal"}:
            raise ValueError("baseline must be constant or seasonal")
        if self.window_minutes < 1 or 1440 % self.window_minutes:
            raise ValueError("window_minutes must divide the UTC day")
        if self.seasonal_bin_minutes < 1 or 1440 % self.seasonal_bin_minutes:
            raise ValueError("seasonal_bin_minutes must divide the UTC day")
        if self.history_seconds < 0 or self.n_jobs < 1 or self.seed < 0:
            raise ValueError("history and seed must be nonnegative and n_jobs positive")
        if min(self.fit.n_restarts, self.fit.maxiter, self.fit.beta_max) <= 0:
            raise ValueError("fit restarts, iterations, and maximum decay must be positive")
        if self.expgrid.K < 2 or not 0 < self.expgrid.beta_min < self.expgrid.beta_max:
            raise ValueError("ExpGrid requires K >= 2 and 0 < beta_min < beta_max")
        shock = self.shocks
        if (not 0 < shock.quantile < 1 or min(shock.min_separation_minutes,
                shock.half_width_minutes, shock.window_minutes) <= 0 or
                shock.half_width_minutes % shock.window_minutes):
            raise ValueError("invalid shock quantile, spacing, or event-window lengths")
        forecast = self.forecast
        if (forecast.horizon_seconds < 1 or (self.window_minutes * 60) % forecast.horizon_seconds
                or forecast.ewma_halflife_minutes <= 0 or forecast.dm_lag < 0):
            raise ValueError("forecast horizon must divide the fit block and have a positive half-life and nonnegative HAC lag")
        if not 1 <= self.dates.timeseries.day_of_month <= 31:
            raise ValueError("day_of_month must be in [1, 31]")
        date.fromisoformat(str(self.dates.pilot))
        compare = self.dates.compare
        day_range(compare.start, compare.end)


def _replace(default, mapping):
    from dataclasses import fields, is_dataclass, replace

    if not isinstance(mapping, dict):
        raise ValueError(f"expected a YAML mapping for {type(default).__name__}")
    allowed = {item.name for item in fields(default)}
    unknown = set(mapping) - allowed
    if unknown:
        raise ValueError(f"unrecognized {type(default).__name__} keys: {sorted(unknown)}")
    overrides = {}
    for key, value in mapping.items():
        old = getattr(default, key)
        if is_dataclass(old):
            overrides[key] = _replace(old, value)
        elif isinstance(old, str) and isinstance(value, date):
            overrides[key] = value.isoformat()
        elif isinstance(old, int) and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError(f"{key} must be an integer")
        elif isinstance(old, float) and (isinstance(value, bool) or not isinstance(value, (float, int))):
            raise ValueError(f"{key} must be numeric")
        else:
            overrides[key] = value
    return replace(default, **overrides)


def load_config(path=Path("configs/default.yaml"), overrides=()):
    mapping = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(mapping, dict):
        raise ValueError("config must be a YAML mapping")
    for override in overrides:
        key, separator, value = override.partition("=")
        if not separator or not all(key.split(".")):
            raise ValueError(f"expected --set key=value, got {override!r}")
        parent = mapping
        parts = key.split(".")
        for part in parts[:-1]:
            parent = parent.setdefault(part, {})
            if not isinstance(parent, dict):
                raise ValueError(f"{part} is not a config mapping")
        parent[parts[-1]] = yaml.safe_load(value)
    return _replace(Config(), mapping)


def day_range(start, end):
    start, end = date.fromisoformat(str(start)), date.fromisoformat(str(end))
    if end < start:
        raise ValueError("end date precedes start date")
    return [stamp.date() for stamp in pd.date_range(start, end, freq="D")]
