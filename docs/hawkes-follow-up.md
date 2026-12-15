# BTCUSDT trade arrivals at one to five seconds

**ExpGrid produced the lowest one-second count RMSE in our Binance spot sample.** Its edge over a fast EWMA was 0.7%. The EWMA led at two through five seconds.

## Walk-forward forecast

The sample covers 4–10 March 2024. Each model uses the previous 30-minute block for estimation and updates its state through the forecast origin. Targets are non-overlapping counts at each horizon. The fast EWMA uses a half-life of five completed bins. We also test the five-minute EWMA, persistence and Poisson. RMSE is in events per forecast bin.

| Horizon | Persistence | Fast EWMA | ExpGrid | Lowest RMSE |
| --- | ---: | ---: | ---: | --- |
| 1 s | 19.09 | 16.86 | **16.74** | ExpGrid |
| 2 s | 32.72 | **28.91** | 29.09 | Fast EWMA |
| 3 s | 45.09 | **39.74** | 40.37 | Fast EWMA |
| 4 s | 56.47 | **49.84** | 51.00 | Fast EWMA |
| 5 s | 66.20 | **59.21** | 60.97 | Fast EWMA |

At one second, ExpGrid beat persistence by 12.3% over 603,000 origins and had the best RMSE on six of seven days. The pooled ranking survived restriction to the 401,400 one-second origins whose training fits all reported convergence. The small edge over the fast EWMA is evidence from one week of event counts.

![RMSE relative to the persistence baseline, by forecast horizon](../results/forecast-short/20261215T022441447160Z-ede25f93/short_horizon_forecast.png)

## Branching ratios and timestamp ties

The previous ExpGrid boundary flag agreed exactly with the presence of a zero or near-zero weight in 332 of 336 fits. The grid fixes its decay rates, so the revised diagnostic reports zero fitted decay boundary hits and records sparsity and endpoint mass separately. Median branching remains **0.799** (middle half **0.713–0.866**). Four fits have optimiser warnings, five give $n\ge1$, and the nominal marginal KS check passes in zero windows. Exp-3 won BIC in 314 windows. The ExpGrid estimate measures excitation under a different, more flexible kernel.

Across the comparison week, **54.4% of aggregate-trade rows** shared a millisecond timestamp with another row. On two representative days, changing the random seed under the default tie rule moved the median fastest Exp-3 decay by less than 0.01 ms. Changing the event construction had a much larger effect.

| Tie rule | Fastest decay, median | That component's branching mass, median |
| --- | ---: | ---: |
| Collapse by timestamp and side | 7.49 ms | 0.272 |
| Keep the first row per timestamp | 8.17 ms | 0.276 |
| Jitter every row | 0.26 ms | 0.380 |

All 96 half-hour windows enter each row. The same pattern holds on the 51 matched windows without optimiser or decay-bound flags across the three rules. Short-lived clustering survives the first-row rule, which uses no random offsets. The estimated sub-millisecond component under jitter-all is sensitive to preserving tied rows and assigning their order within the timestamp tick.

## Monthly samples and the criticality debate

The monthly sample covers **71 days**, one per month from January 2021 through November 2026. December's 15th-day archive was still pending at the cutoff. The median of daily medians was **0.439 for Exp-1** and **0.806 for ExpGrid**. On the sampled days, the annual ExpGrid median declined from 0.893 in 2022 to 0.792 in 2024 and 0.735 in January–November 2026. The shaded bands show the middle half of each sampled day's 30-minute fits. Binance spot archives switched from millisecond to microsecond timestamps in January 2025, which complicates comparisons across that date. [Binance public-data documentation](https://github.com/binance/binance-public-data#spot)

![Monthly median branching ratios and within-day interquartile ranges](../results/timeseries/20261215T023244314257Z-9b3963b3/F5a_monthly_branching.png)

[Hardiman, Bercot and Bouchaud (2013)](https://www.cfm.com/critical-reflexivity-in-financial-markets-a-hawkes-process-analysis/) reported near-critical Hawkes fits to E-mini S&P 500 futures **mid-price changes** with power-law memory. [Hardiman and Bouchaud (2014)](https://doi.org/10.1103/PhysRevE.90.062807) used a large-window count mean–variance estimator to support that interpretation. [Filimonov and Sornette (2012)](https://doi.org/10.1103/PhysRevE.85.056108) reported increasing endogeneity in the same futures market. Their [2015 calibration study](https://doi.org/10.1080/14697688.2015.1032544) showed how regime mixtures and timestamp grouping can inflate Hawkes branching estimates.

Here the events are **BTCUSDT aggregate trades**, the fit windows are 30 minutes, and the slowest grid component has a 300-second e-folding time. The higher branching estimate with a flexible kernel is consistent with the importance of modelling longer memory. The tie sensitivity illustrates the calibration concern. This design does not establish a universal branching ratio or settle near-criticality in futures.

[Forecast scores](../results/forecast-short/20261215T022441447160Z-ede25f93/metrics.csv) · [Exp-3 component summaries](../results/robustness/20261215T022441447670Z-dba71b3b/exp3_component_summary.csv) · [Monthly estimates](../results/timeseries/20261215T023244314257Z-9b3963b3/daily_branching.csv) · [Run summary](../results/summary.md)
