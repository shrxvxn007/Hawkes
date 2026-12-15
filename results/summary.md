# BTCUSDT trade arrivals

## Pilot

Run [20261122T174605255383Z-1ff78776](pilot/20261122T174605255383Z-1ff78776/metadata.json). spot BTCUSDT, 96 fits.

**GO**.

| Median n | Flagged fraction | Lower Exp-1 KS fraction |
| --- | --- | --- |
| 0.4958 | 0.04167 | 1 |

## Compare

Run [20261215T022441447163Z-dba71b3b](compare/20261215T022441447163Z-dba71b3b/metadata.json). spot BTCUSDT, 1,680 fits.

| model | n_median | n_q25 | n_q75 | delta_aic_median | delta_bic_median | best_bic_fraction | ks_pass_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Poisson | 0 | 0 | 0 | 2.318e+04 | 2.316e+04 | 0 | 0 |
| Exp-1 | 0.4701 | 0.3972 | 0.5366 | 0 | 0 | 0 | 0 |
| Exp-2 | 0.6047 | 0.5506 | 0.6813 | -745.6 | -729.7 | 0.002976 | 0 |
| Exp-3 | 0.7037 | 0.6231 | 0.7931 | -874.6 | -842.5 | 0.9345 | 0 |
| ExpGrid | 0.7986 | 0.7134 | 0.8664 | -762.2 | -683.4 | 0.0625 | 0 |

The median ExpGrid fit used 8 active grid weights. We report the fixed-decay grid endpoint mass separately from fitted decay boundary flags.

## Seasonality

Run [20261122T174717714264Z-dba71b3b](seasonality/20261122T174717714264Z-dba71b3b/metadata.json). spot BTCUSDT, 1,344 fits.

| model | constant | seasonal | seasonal_minus_constant |
| --- | --- | --- | --- |
| Exp-1 | 0.4701 | 0.4736 | 0.001374 |
| ExpGrid | 0.7986 | 0.8547 | 0.03616 |

## Timeseries

Run [20261215T023244314257Z-9b3963b3](timeseries/20261215T023244314257Z-9b3963b3/metadata.json). spot BTCUSDT, 6,816 fits.

Sample dates from 2021-01-15 through 2026-11-15 (71 total).

| model | min_daily_median | max_daily_median | median_of_daily_medians |
| --- | --- | --- | --- |
| Exp-1 | 0.1244 | 0.706 | 0.439 |
| ExpGrid | 0.5988 | 0.9543 | 0.8062 |

Months without a sampled archive in this run were 2026-12.

## Shocks

Run [20261122T174632238456Z-a14f102a](shocks/20261122T174632238456Z-a14f102a/metadata.json). spot BTCUSDT, 144 fits.

The event study includes 6 eligible events.

| period | mu | n | rate |
| --- | --- | --- | --- |
| Before | 12.58 | 0.5179 | 32.67 |
| After | 16.43 | 0.5125 | 33.62 |

## Forecast

Run [20261122T175001978846Z-8194b47d](forecast/20261122T175001978846Z-8194b47d/metadata.json). spot BTCUSDT, 1,008 fits.

| model | observations | unavailable_predictions | mae | rmse | log_rmse | poisson_deviance | relative_rmse | dm_reference | dm_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Previous minute | 10050 | 0 | 265.3 | 507.3 | 0.3433 | 140 | 1 | — | — |
| EWMA | 10050 | 0 | 281.6 | 561.6 | 0.3382 | 155.1 | 1.107 | — | — |
| Poisson | 10050 | 0 | 395.3 | 759.5 | 0.4637 | 306 | 1.497 | — | — |
| Exp-1 | 10050 | 0 | 398.3 | 760.3 | 0.4651 | 305.5 | 1.499 | Previous minute | 1.474e-10 |
| Exp-2 | 10050 | 0 | 393.6 | 736.2 | 0.4608 | 290.6 | 1.451 | Previous minute | 3.22e-11 |

Lowest test RMSE was **Previous minute**.

Exp-2 had higher test RMSE relative to EWMA (31.1% difference).

Exp-1 had higher test RMSE relative to EWMA (35.4% difference).

## Forecast short

Run [20261215T022441447160Z-ede25f93](forecast-short/20261215T022441447160Z-ede25f93/metadata.json). spot BTCUSDT, 1,680 fits.

| horizon_seconds | model | observations | rmse | relative_rmse |
| --- | --- | --- | --- | --- |
| 1 | ExpGrid | 603000 | 16.74 | 0.8768 |
| 2 | EWMA (5 bins) | 301500 | 28.91 | 0.8833 |
| 3 | EWMA (5 bins) | 201000 | 39.74 | 0.8814 |
| 4 | EWMA (5 bins) | 150750 | 49.84 | 0.8826 |
| 5 | EWMA (5 bins) | 120600 | 59.21 | 0.8945 |

[All models and metrics](forecast-short/20261215T022441447160Z-ede25f93/metrics.csv) · [Convergence subset](forecast-short/20261215T022441447160Z-ede25f93/metrics_converged.csv) · [Daily scores](forecast-short/20261215T022441447160Z-ede25f93/metrics_by_day.csv)

## Robustness

Run [20261215T022441447670Z-dba71b3b](robustness/20261215T022441447670Z-dba71b3b/metadata.json). spot BTCUSDT, 2,448 fits.

| setting | value | median | q25 | q75 |
| --- | --- | --- | --- | --- |
| tie_mode | collapse_taker | 0.4667 | 0.4002 | 0.52 |
| tie_mode | jitter_all | 0.4999 | 0.4571 | 0.5556 |
| tie_mode | drop_dupes | 0.4646 | 0.3981 | 0.5197 |
| seed | 20261122 | 0.4667 | 0.4002 | 0.52 |
| seed | 20261123 | 0.4667 | 0.4002 | 0.52 |
| seed | 20261124 | 0.4667 | 0.4002 | 0.52 |
| seed | 20261125 | 0.4667 | 0.4002 | 0.52 |
| seed | 20261126 | 0.4667 | 0.4002 | 0.52 |
| window_minutes | 10 | 0.4492 | 0.3839 | 0.5119 |
| window_minutes | 30 | 0.4667 | 0.4002 | 0.52 |
| window_minutes | 60 | 0.4796 | 0.4193 | 0.5402 |
| history_seconds | 0 | 0.4666 | 0.3999 | 0.5199 |
| history_seconds | 300 | 0.4667 | 0.4002 | 0.52 |
| side | all | 0.4667 | 0.4002 | 0.52 |
| side | buys | 0.4017 | 0.337 | 0.4764 |
| side | sells | 0.4609 | 0.3977 | 0.5409 |

### Fastest Exp-3 component

| value | sample | windows | decay_ms_median | mass_median |
| --- | --- | --- | --- | --- |
| collapse_taker | all | 96 | 7.494 | 0.2722 |
| jitter_all | all | 96 | 0.2564 | 0.3804 |
| drop_dupes | all | 96 | 8.172 | 0.2759 |
| collapse_taker | matched_converged | 51 | 7.452 | 0.256 |
| jitter_all | matched_converged | 51 | 0.2485 | 0.365 |
| drop_dupes | matched_converged | 51 | 8.121 | 0.2521 |

## Figure burst

Run [20261122T175053669427Z-1ff78776](figure-burst/20261122T175053669427Z-1ff78776/metadata.json). spot BTCUSDT, 2 fits.

## Fit diagnostics

| Experiment | Model | Any flag | n_ge_1 | at_bound | optimizer_failure | hessian_not_pd | empty_window | KS pass fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pilot | Poisson | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pilot | Exp-1 | 0.04167 | 0 | 0 | 0.04167 | 0 | 0 | 0 |
| compare | Poisson | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| compare | Exp-1 | 0.1042 | 0 | 0 | 0.1042 | 0 | 0 | 0 |
| compare | Exp-2 | 0.1339 | 0 | 0 | 0.1339 | 0 | 0 | 0 |
| compare | Exp-3 | 0.1548 | 0 | 0 | 0.1548 | 0 | 0 | 0 |
| compare | ExpGrid | 0.02679 | 0.01488 | 0 | 0.0119 | 0 | 0 | 0 |
| seasonality | Exp-1 | 0.1086 | 0 | 0 | 0.1086 | 0 | 0 | 0 |
| seasonality | ExpGrid | 0.9866 | 0.03125 | 0.9821 | 0.0119 | 0 | 0 | 0 |
| timeseries | Exp-1 | 0.09419 | 0 | 0 | 0.09419 | 0 | 0 | 0.0005869 |
| timeseries | ExpGrid | 0.02406 | 0.01731 | 0 | 0.006749 | 0 | 0 | 0.008803 |
| shocks | Exp-1 | 0.07639 | 0 | 0 | 0.07639 | 0 | 0 | 0 |
| forecast | Poisson | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| forecast | Exp-1 | 0.1042 | 0 | 0 | 0.1042 | 0 | 0 | 0 |
| forecast | Exp-2 | 0.1339 | 0 | 0 | 0.1339 | 0 | 0 | 0 |
| forecast-short | Poisson | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| forecast-short | Exp-1 | 0.1042 | 0 | 0 | 0.1042 | 0 | 0 | 0 |
| forecast-short | Exp-2 | 0.1339 | 0 | 0 | 0.1339 | 0 | 0 | 0 |
| forecast-short | Exp-3 | 0.1548 | 0 | 0 | 0.1548 | 0 | 0 | 0 |
| forecast-short | ExpGrid | 0.02679 | 0.01488 | 0 | 0.0119 | 0 | 0 | 0 |
| robustness | Exp-1 | 0.1042 | 0 | 0 | 0.1042 | 0 | 0 | 0 |
| robustness | Exp-3 | 0.1641 | 0 | 0 | 0.1628 | 0.001302 | 0 | 0 |
| figure-burst | Poisson | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| figure-burst | Exp-1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

The ExpGrid bound rate in older runs counted zero weights. Updated fits reserve the flag for estimated decay rates and report grid sparsity separately.

KS p-values are nominal after fitting on the same events. The QQ plot and KS statistic show marginal fit. Residual dependence can remain.

A stationary interpretation of n requires n below unity. Nonstationarity, time-of-day effects, tie handling, short windows and kernel choice all affect the estimated branching ratio.

## Figures

- pilot branching [PNG](pilot/20261122T174605255383Z-1ff78776/pilot_branching.png) [SVG](pilot/20261122T174605255383Z-1ff78776/pilot_branching.svg)
- F2 rescaled qq [PNG](compare/20261215T022441447163Z-dba71b3b/F2_rescaled_qq.png) [SVG](compare/20261215T022441447163Z-dba71b3b/F2_rescaled_qq.svg)
- F4 branching by kernel [PNG](compare/20261215T022441447163Z-dba71b3b/F4_branching_by_kernel.png) [SVG](compare/20261215T022441447163Z-dba71b3b/F4_branching_by_kernel.svg)
- F7 kernels [PNG](compare/20261215T022441447163Z-dba71b3b/F7_kernels.png) [SVG](compare/20261215T022441447163Z-dba71b3b/F7_kernels.svg)
- F3 intraday seasonality [PNG](seasonality/20261122T174717714264Z-dba71b3b/F3_intraday_seasonality.png) [SVG](seasonality/20261122T174717714264Z-dba71b3b/F3_intraday_seasonality.svg)
- F5a monthly branching [PNG](timeseries/20261215T023244314257Z-9b3963b3/F5a_monthly_branching.png) [SVG](timeseries/20261215T023244314257Z-9b3963b3/F5a_monthly_branching.svg)
- F5b shocks [PNG](shocks/20261122T174632238456Z-a14f102a/F5b_shocks.png) [SVG](shocks/20261122T174632238456Z-a14f102a/F5b_shocks.svg)
- F6 forecast [PNG](forecast/20261122T175001978846Z-8194b47d/F6_forecast.png) [SVG](forecast/20261122T175001978846Z-8194b47d/F6_forecast.svg)
- short horizon forecast [PNG](forecast-short/20261215T022441447160Z-ede25f93/short_horizon_forecast.png) [SVG](forecast-short/20261215T022441447160Z-ede25f93/short_horizon_forecast.svg)
- F1 burst [PNG](figure-burst/20261122T175053669427Z-1ff78776/F1_burst.png) [SVG](figure-burst/20261122T175053669427Z-1ff78776/F1_burst.svg)
- F1 simulated burst [PNG](figure-burst/20261122T175053669427Z-1ff78776/F1_simulated_burst.png) [SVG](figure-burst/20261122T175053669427Z-1ff78776/F1_simulated_burst.svg)
