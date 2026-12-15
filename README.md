# Hawkes models of BTCUSDT trade arrivals

How much BTC trading activity does a self-exciting process attribute to earlier trades? For a kernel `φ(u) = Σ αₚ exp(−βₚu)`, the branching ratio `n = Σ αₚ/βₚ` is the expected number of direct offspring per event. In a stationary Hawkes model, it is also the endogenous event fraction. The conditional MLE can put `n` at or above unity, where the stationary fraction interpretation breaks down.

Binance aggTrades aggregate fills at a price. Several price levels can correspond to one taker order. The default groups rows by timestamp and taker side, then jitters remaining ties within the original clock resolution using a stable date seed. The robustness experiment also jitters all rows or keeps the first row at each timestamp. Nonstationarity and intraday seasonality can inflate `n`. Finite windows, how much prior history is carried in, and the chosen kernel also affect the estimate. The background rate is a model component and cannot identify causally exogenous news. KS p-values are descriptive after in-window estimation. The DM test uses a HAC estimate with the baseline selected by test RMSE.

## Published results

The [short-horizon follow-up](docs/hawkes-follow-up.md) covers the forecast comparison, timestamp sensitivity and monthly sample. ExpGrid reduced one-second count RMSE by 12.3% versus persistence and 0.7% versus the five-bin EWMA. The five-bin EWMA led at two through five seconds. In the original one-minute test, persistence had the lowest RMSE across 10,050 matched forecasts.

The [results summary](results/summary.md) indexes the experiment runs, figures and diagnostics. The repository includes the completed run outputs. The reproduction commands below fetch and cache the input archives locally.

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
| `python -m hawkesbtc forecast-short` | 1–5 second walk-forward forecasts, with daily scores and a matched convergence check |
| `python -m hawkesbtc robustness` | Sensitivity to ties, seeds, window length, history and side. Includes Exp-3 decay times and component masses across tie rules and jitter seeds |
| `python -m hawkesbtc report` | `results/summary.md` with the latest completed runs and links |

Use `--config` or `--set key=value` after a command. Examples include `compare --set n_jobs=4`, `download --set market=futures_um`, and `timeseries --set dates.timeseries.start=2024-03 --set dates.timeseries.end=2024-03`. Each completed run stores its config, package versions, fit flags and runtime. Plots are available as 300 dpi PNG and SVG. Fit rows with flags remain in the descriptive summaries.

`forecast-short` fits Poisson, Exp-1/2/3 and ExpGrid once per half-hour training block. It uses non-overlapping bins at each horizon and compares forecasts on the same valid origins within that horizon. Persistence uses the last completed bin. The two EWMAs use a five-minute and a five-bin half-life at default settings. The single-horizon command also accepts `--set forecast.horizon_seconds=5`. The realised-variance option uses the original minute horizon.

`at_bound` flags estimated decay rates near their optimiser bounds. ExpGrid fixes its decay rates and records near-zero weights and branching mass at each grid endpoint as separate diagnostics.

## Measured performance

Warm benchmark on the development Mac recorded 2.77 ms per Exp-3 likelihood and gradient at 100,000 events, and 0.357 s for an eight-restart Exp-1 fit on 48,634 simulated events. These timings exclude first-time JIT compilation. The pilot took 8.9 s with one worker. The seven-day kernel comparison took 3 min 48 s with four workers. Real-data runtimes are recorded in the run metadata.
