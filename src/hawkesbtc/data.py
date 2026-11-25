"""Binance archive integrity, parsing, event construction and window extraction."""
from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
import json
import logging
import re
import tempfile
from time import sleep
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

LOGGER = logging.getLogger(__name__)
SECONDS_PER_DAY = 86400
US_PER_SECOND = 1000000
EPOCH = date(1970, 1, 1)
COLUMNS = ["agg_trade_id", "price", "qty", "first_trade_id", "last_trade_id",
           "transact_time", "is_buyer_maker", "is_best_match"]
PARQUET_COLUMNS = ["ts_us", "price", "qty", "is_buyer_maker", "n_fills"]


class ArchiveUnavailable(FileNotFoundError):
    """Binance returned HTTP 404 for the date."""


def day_start_us(day):
    return (day - EPOCH).days * SECONDS_PER_DAY * US_PER_SECOND


def download_session():
    session = requests.Session()
    retry = Retry(total=4, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",), respect_retry_after_header=True)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def archive_url(day, market, symbol):
    market_path = {"spot": "spot", "futures_um": "futures/um"}[market]
    name = f"{symbol}-aggTrades-{day}.zip"
    return f"https://data.binance.vision/data/{market_path}/daily/aggTrades/{symbol}/{name}"


def _verify(path, expected):
    with path.open("rb") as handle:
        digest = sha256()
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        path.unlink()
        raise ValueError(f"SHA-256 mismatch for {path}")


def _get(session, url, stream=False):
    response = session.get(url, timeout=(15, 90), stream=stream)
    if response.status_code == 404:
        response.close()
        raise ArchiveUnavailable(url)
    response.raise_for_status()
    return response




def _stream_archive(session, url, path, expected):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        with _get(session, url, stream=True) as response, temporary.open("wb") as file:
            for block in response.iter_content(2**20):
                if block:
                    file.write(block)
        _verify(temporary, expected)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def download_day(day, market, symbol, root=Path("data"), session=None):
    url = archive_url(day, market, symbol)
    path = Path(root) / "raw" / market / symbol / url.rsplit("/", 1)[-1]
    marker = Path(f"{path}.CHECKSUM")
    path.parent.mkdir(parents=True, exist_ok=True)
    if session is None:
        with download_session() as owned:
            return download_day(day, market, symbol, root, owned)
    try:
        if path.exists() and marker.exists():
            checksum = marker.read_text()
        else:
            with _get(session, url + ".CHECKSUM") as response:
                checksum = response.text
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?(\S+)\s*", checksum)
        if match is None or match[2] != path.name:
            raise ValueError(f"invalid checksum manifest for {path.name}")
        expected = match[1].lower()
        if path.exists():
            _verify(path, expected)
        else:
            for attempt in range(3):
                try:
                    _stream_archive(session, url, path, expected)
                    break
                except (requests.ConnectionError, requests.Timeout,
                        requests.exceptions.ChunkedEncodingError):
                    if attempt == 2:
                        raise
                    sleep(0.5 * 2**attempt)
        marker.write_text(checksum)
        return path
    except ArchiveUnavailable:
        raise
    except (OSError, requests.RequestException, ValueError) as exc:
        raise ValueError(f"{day} ({path.name}): {exc}") from exc


def parse_csv(handle):
    first = handle.readline()
    handle.seek(0)
    if not first:
        raise ValueError("empty aggTrades CSV")
    if isinstance(first, bytes):
        first = first.decode("utf-8-sig")
    first = first.lstrip("\ufeff")
    fields = first.strip().split(",")
    try:
        int(fields[0])
        header = None
    except ValueError:
        header = 0
    if len(fields) not in (7, 8):
        raise ValueError(f"expected seven or eight aggTrades columns, got {len(fields)}")
    names = COLUMNS[:len(fields)]
    integers = ["agg_trade_id", "first_trade_id", "last_trade_id", "transact_time"]
    dtypes = dict.fromkeys(integers, "int64")
    dtypes.update(price="float64", qty="float64", is_buyer_maker="bool", is_best_match="bool")
    frame = pd.read_csv(handle, names=names, header=header, dtype=dtypes)
    if frame.empty:
        raise ValueError("aggTrades CSV has no trades")
    duplicate_count = int(frame.duplicated().sum())
    if duplicate_count:
        LOGGER.warning("Dropped %s exact duplicate aggTrades", duplicate_count)
        frame = frame.drop_duplicates()
    ticks = frame.transact_time.to_numpy()
    microseconds = ticks > 10**15
    if np.any(ticks <= 0) or np.any(microseconds != microseconds[0]):
        raise ValueError("invalid or mixed timestamp units")
    if not frame.transact_time.is_monotonic_increasing:
        raise ValueError("timestamps are not monotone non-decreasing")
    if not frame.agg_trade_id.is_unique:
        raise ValueError("agg_trade_id is not unique after exact deduplication")
    if (not np.isfinite(frame[["price", "qty"]].to_numpy()).all() or
            (frame.price <= 0).any() or (frame.qty <= 0).any()):
        raise ValueError("price and quantity must be finite and positive")
    resolution = 1 if microseconds[0] else 1000
    fills = frame.last_trade_id - frame.first_trade_id + 1
    if (fills <= 0).any() or (fills > np.iinfo(np.int32).max).any():
        raise ValueError("invalid number of fills")
    clean = pd.DataFrame({"ts_us": ticks * resolution, "price": frame.price.to_numpy(),
                          "qty": frame.qty.to_numpy(),
                          "is_buyer_maker": frame.is_buyer_maker.to_numpy(),
                          "n_fills": fills.to_numpy(dtype=np.int32)})
    meta = {"resolution_us": resolution, "timestamp_unit": "us" if resolution == 1 else "ms",
            "exact_duplicates_dropped": duplicate_count}
    return clean, meta


def processed_path(day, config, root):
    return Path(root) / "processed" / config.market / config.symbol / f"{day}.parquet"


def clean_day(day, config, root=Path("data"), *, verify_raw=False):
    path = processed_path(day, config, root)
    if path.exists() and not verify_raw:
        return path
    archive = download_day(day, config.market, config.symbol, root)
    temporary = None
    try:
        with zipfile.ZipFile(archive) as zipped:
            entries = [entry for entry in zipped.infolist()
                       if not entry.is_dir() and entry.filename.endswith(".csv")]
            if len(entries) != 1:
                raise ValueError("expected one CSV in archive")
            with zipped.open(entries[0]) as handle:
                frame, metadata = parse_csv(handle)
        start = day_start_us(day)
        if frame.ts_us.iloc[0] < start or frame.ts_us.iloc[-1] >= start + SECONDS_PER_DAY * US_PER_SECOND:
            raise ValueError("timestamps outside the archive's UTC day")
        metadata["archive_sha256"] = Path(f"{archive}.CHECKSUM").read_text().split()[0].lower()
        arrow = pa.Table.from_pandas(frame, preserve_index=False)
        arrow = arrow.replace_schema_metadata({**(arrow.schema.metadata or {}),
                                               b"hawkesbtc": json.dumps(metadata).encode()})
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
        pq.write_table(arrow, temporary)
        temporary.replace(path)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as exc:
        raise ValueError(f"{day} ({archive.name}): {exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def load_clean(day, config, root):
    path = clean_day(day, config, root)
    try:
        table = pq.read_table(path, columns=PARQUET_COLUMNS)
        return table.to_pandas(), json.loads(table.schema.metadata[b"hawkesbtc"])
    except (KeyError, ValueError, OSError, TypeError) as exc:
        raise ValueError(f"{day} ({path.name}): {exc}") from exc


def tie_events(frame, day, mode, seed, resolution_us):
    """Return second offsets, event records and the fraction of raw rows in ties."""
    raw = frame.ts_us
    fraction = float(raw.duplicated(keep=False).mean()) if len(frame) else 0.0
    if mode == "collapse_taker":
        frame = frame.groupby(["ts_us", "is_buyer_maker"], sort=False, as_index=False).agg(
            price=("price", "last"), qty=("qty", "sum"), n_fills=("n_fills", "sum"))
        jitter = frame.ts_us.duplicated(keep=False).to_numpy()
    elif mode == "drop_dupes":
        frame = frame.drop_duplicates("ts_us")
        jitter = np.zeros(len(frame), dtype=bool)
    elif mode == "jitter_all":
        jitter = np.ones(len(frame), dtype=bool)
    else:
        raise ValueError(f"unrecognized tie mode {mode!r}")
    # Use a stable date-derived seed rather than Python's process-randomized hash.
    rng = np.random.default_rng(np.random.SeedSequence([seed, day.toordinal()]))
    ticks = (frame.ts_us.to_numpy() - day_start_us(day)).astype(float)
    width = resolution_us
    base = ticks[jitter].copy()
    offsets = base + rng.uniform(0, width, len(base))
    ticks[jitter] = np.minimum(offsets, np.nextafter(base + width, base))
    order = np.argsort(ticks, kind="stable")
    ticks = ticks[order]
    if np.any(np.diff(ticks) <= 0):
        # Resolve exceptionally close uniforms deterministically at float precision.
        for i in np.flatnonzero(np.diff(ticks) <= 0):
            ticks[i + 1] = np.nextafter(ticks[i], np.inf)
        for i in np.flatnonzero(np.diff(ticks) <= 0):
            while i + 1 < len(ticks) and ticks[i + 1] <= ticks[i]:
                ticks[i + 1] = np.nextafter(ticks[i], np.inf)
                i += 1
    seconds = ticks / US_PER_SECOND
    for i in np.flatnonzero(np.diff(seconds) <= 0):
        while i + 1 < len(seconds) and seconds[i + 1] <= seconds[i]:
            seconds[i + 1] = np.nextafter(seconds[i], np.inf)
            i += 1
    if np.any(np.diff(seconds) <= 0):
        raise ValueError(f"{day}: tie handling failed to create strictly increasing times")
    return seconds, frame.iloc[order].reset_index(drop=True), fraction


@dataclass(frozen=True)
class DayEvents:
    day: date
    times: np.ndarray
    tie_fraction: float
    aggtrades: int
    resolution_us: int


def load_day(day, config, root, side="all", with_prices=False):
    frame, metadata = load_clean(day, config, root)
    resolution = metadata["resolution_us"]
    times, events, fraction = tie_events(frame, day, config.tie_mode, config.seed, resolution)
    if side != "all":
        if side not in {"buys", "sells"}:
            raise ValueError(f"unrecognized taker side {side}")
        times = times[events.is_buyer_maker.to_numpy() == (side == "sells")]
    result = DayEvents(day, times, fraction, len(frame), resolution)
    return (result, frame) if with_prices else result


def window_events(times, start, duration, history_seconds):
    """Use (start, end] for events and [start-history, start) for history."""
    left, right = times.searchsorted([start, start + duration], side="right")
    past, zero = times.searchsorted([start - history_seconds, start], side="left")
    return times[left:right] - start, times[past:zero] - start


def adjacent_times(day, days, before_seconds):
    """Reference an analysis day to midnight, adding available boundary data."""
    today = days[day].times
    pieces = []
    count = int(np.ceil(before_seconds / SECONDS_PER_DAY))
    for offset in range(count, 0, -1):
        previous = days.get(day - timedelta(days=offset))
        if previous is not None:
            threshold = offset * SECONDS_PER_DAY - before_seconds
            pieces.append(previous.times[previous.times >= threshold] - offset * SECONDS_PER_DAY)
    pieces.append(today)
    tomorrow = days.get(day + timedelta(days=1))
    if tomorrow is not None and len(tomorrow.times) and tomorrow.times[0] == 0:
        pieces.append(np.array([float(SECONDS_PER_DAY)]))
    return np.concatenate(pieces) if len(pieces) > 1 else today
