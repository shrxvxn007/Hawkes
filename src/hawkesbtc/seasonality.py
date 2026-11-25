"""Leave-one-day-out UTC activity profiles."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Seasonality:
    rates: np.ndarray
    bin_seconds: int

    def at(self, seconds):
        bins = np.floor(np.asarray(seconds) / self.bin_seconds).astype(int)
        return self.rates[bins % len(self.rates)]

    def primitive(self, seconds):
        seconds = np.asarray(seconds)
        bins = np.floor(seconds / self.bin_seconds).astype(int)
        days, index = np.divmod(bins, len(self.rates))
        prefix = np.r_[0.0, np.cumsum(self.rates) * self.bin_seconds]
        return days * prefix[-1] + prefix[index] + (seconds % self.bin_seconds) * self.rates[index]


def leave_one_out(day_times, held_out, bin_minutes=5):
    """Estimate a normalized profile using only the other supplied days."""
    width = 60 * bin_minutes
    if width <= 0 or 86400 % width:
        raise ValueError("seasonal_bin_minutes must divide one UTC day")
    train = [np.histogram(times, bins=np.arange(0, 86401, width))[0]
             for day, times in day_times.items() if day != held_out]
    if not train:
        raise ValueError("seasonal fits require at least two distinct days")
    counts = np.sum(train, axis=0, dtype=float)
    if not counts.sum():
        raise ValueError("seasonal training days have no events")
    return Seasonality(counts / counts.mean(), width)


def baseline_terms(times, duration, start_seconds=0, profile=None):
    edges = np.r_[0.0, times, duration]
    if profile is None:
        return np.ones(len(times)), float(duration), np.diff(edges)
    cumulative = profile.primitive(start_seconds + edges)
    return profile.at(start_seconds + times), float(cumulative[-1] - cumulative[0]), np.diff(cumulative)
