from datetime import date
from hashlib import sha256
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from hawkesbtc.data import day_start_us, download_day, parse_csv, tie_events, window_events
from hawkesbtc.seasonality import baseline_terms, leave_one_out


@pytest.mark.parametrize("header,resolution", [(False, 1000), (True, 1)])
def test_parse_formats(header, resolution):
    stamp = day_start_us(date(2025, 1, 1)) // resolution
    pattern = f"0,100,0.25,7,8,{stamp},False"
    if header:
        raw = "agg_trade_id,price,qty,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
    else:
        raw = ""
        pattern += ",True"
    frame, meta = parse_csv(BytesIO((raw + pattern + "\n" + pattern + "\n").encode()))
    assert len(frame) == 1
    assert frame.ts_us.iloc[0] == stamp * resolution
    assert frame.n_fills.iloc[0] == 2
    assert frame.n_fills.dtype == np.int32
    assert meta["exact_duplicates_dropped"] == 1
    assert meta["resolution_us"] == resolution


@pytest.mark.parametrize("mode,count", [("collapse_taker", 3), ("jitter_all", 4), ("drop_dupes", 2)])
def test_ties(mode, count):
    day = date(2025, 1, 1)
    stamp = day_start_us(day)
    frame = pd.DataFrame({"ts_us": stamp + np.array([1000, 1000, 1000, 2000]),
                          "price": [99., 100., 101., 99.], "qty": [1., 2., 3., 4.],
                          "is_buyer_maker": [False, False, True, True], "n_fills": [1, 2, 1, 1]})
    times, events, fraction = tie_events(frame, day, mode, 17, 1000)
    assert np.all(np.diff(times) > 0)
    np.testing.assert_array_equal(times, tie_events(frame, day, mode, 17, 1000)[0])
    assert len(times) == count
    assert fraction == 0.75
    if mode == "collapse_taker":
        assert events.qty.sum() == frame.qty.sum()
        assert events.n_fills.sum() == frame.n_fills.sum()


def test_bad_checksum_deletes_payload(tmp_path):
    day = date(2024, 3, 6)
    name = f"BTCUSDT-aggTrades-{day}.zip"
    response = Mock()
    response.status_code = 200
    response.text = f"{sha256(b'expected').hexdigest()}  {name}\n"
    response.iter_content.return_value = iter([b"corrupt"])
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    session = Mock()
    session.get.return_value = response
    with pytest.raises(ValueError, match=r"2024-03-06.*SHA-256 mismatch"):
        download_day(day, "spot", "BTCUSDT", tmp_path, session)
    assert not [file for file in tmp_path.rglob("*") if file.is_file()]


def test_window_and_leave_one_day_out():
    events, history = window_events(np.array([-3., -2., -1., 0., 1., 4., 5.]), 0., 4., 2.)
    np.testing.assert_array_equal(events, [1., 4.])
    np.testing.assert_array_equal(history, [-2., -1.])
    profile = leave_one_out({"a": [1., 2.], "b": [10., 400.]}, "a")
    exposure, total, increment = baseline_terms(np.array([100., 320.]), 500, profile=profile)
    np.testing.assert_array_equal(exposure, [144, 144])
    assert total == pytest.approx(500 * 144)
    assert total == pytest.approx(increment.sum())
