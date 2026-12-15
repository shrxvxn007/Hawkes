# Hawkes models of BTCUSDT trade arrivals

How much BTC trading activity does a self-exciting process attribute to earlier trades? For a kernel `φ(u) = Σ αₚ exp(−βₚu)`, the branching ratio `n = Σ αₚ/βₚ` is the expected number of direct offspring per event. In a stationary Hawkes model, it is also the endogenous event fraction. The conditional MLE can put `n` at or above unity, where the stationary fraction interpretation breaks down.

Binance aggTrades aggregate fills at a price. Several price levels can correspond to one taker order. The default groups rows by timestamp and taker side, then jitters remaining ties within the original clock resolution using a stable date seed. The robustness experiment also jitters all rows or keeps the first row at each timestamp. Nonstationarity and intraday seasonality can inflate `n`. Finite windows, how much prior history is carried in, and the chosen kernel also affect the estimate. The background rate is a model component and cannot identify causally exogenous news. KS p-values are descriptive after in-window estimation. The DM test uses a HAC estimate with the baseline selected by test RMSE.

## Published results

The [results summary](results/summary.md) links to the figures, fit diagnostics and forecast scores for the completed runs. The main comparison uses Binance spot BTCUSDT from 4–10 March 2024. The monthly workflow was verified on one March 2024 sample day.

On 10,050 matched one-minute forecasts, the previous-minute count had the lowest RMSE (507 events per minute). Exp-2 and Exp-1 Hawkes had RMSEs of 736 and 760, respectively.

The repository includes the completed run outputs. The reproduction commands below fetch and cache the input archives locally.

## Reproduce

Use Python 3.11 or later from the project root. The [Binance archive documentation](https://github.com/binance/binance-public-data) specifies the spot and USD-M futures formats.

```sh
pip install -e .
pytest -q
python benchmarks/bench_likelihood.py
python -m hawkesbtc download --date 2024-03-06
python -m hawkesbtc pilot
```

Read the pilot verdict before running the remaining commands. Data loads are checksum-verified and cached. Experiments fetch missing files, including the previous day for carry-in history. For a local archive cache, place each daily ZIP and its original `.CHECKSUM` in `data/raw/spot/BTCUSDT/` or the equivalent futures directory.

| Command | Outputs |
| --- | --- |
| `python -m hawkesbtc compare` | F2 QQ plot, F4 branching ratios, F7 kernels and AIC/BIC comparison |
| `python -m hawkesbtc figure-burst` | F1 observed and cluster-simulated burst, using the comparison representative when available |
| `python -m hawkesbtc seasonality` | F3 UTC profiles and paired branching ratios |
| `python -m hawkesbtc timeseries` | F5a monthly sample and per-day activity |
| `python -m hawkesbtc shocks` | F5b price-shock study. Optional UTC events go in `configs/events.yaml` |
| `python -m hawkesbtc forecast` | F6 count forecasts. Add `--realized-variance` for the secondary test |
| `python -m hawkesbtc robustness` | Sensitivity to ties, seeds, window length, history and side |
| `python -m hawkesbtc report` | `results/summary.md` with the latest completed runs and links |

Use `--config` or `--set key=value` after a command. Examples include `compare --set n_jobs=4`, `download --set market=futures_um`, and `timeseries --set dates.timeseries.start=2024-03 --set dates.timeseries.end=2024-03`. Each completed run stores its config, package versions, fit flags and runtime. Plots are available as 300 dpi PNG and SVG. Fit rows with flags remain in the descriptive summaries.

## Measured performance

Warm benchmark on the development Mac recorded 2.77 ms per Exp-3 likelihood and gradient at 100,000 events, and 0.357 s for an eight-restart Exp-1 fit on 48,634 simulated events. These timings exclude first-time JIT compilation. The pilot took 8.9 s with one worker. The seven-day kernel comparison took 3 min 48 s with four workers. Real-data runtimes are recorded in the run metadata.
