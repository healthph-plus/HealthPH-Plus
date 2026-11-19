# Initial retrospective forecasting benchmark

Source: the existing [91-day daily aggregate export](../../forecasting/20261028T062743Z_7ad49ebb/daily_series.csv), covering September 1–November 30, 2025 (Asia/Manila). No NLP model was loaded or retrained for this benchmark.

Selection used 56 initial training days and three validation weeks. Model identities were frozen on November 16 before two held-out test weeks. All five candidates fitted successfully, with no exclusions or fallbacks.

| Disease | Selected model | Validation MAE | Test MAE | Test RMSE |
| --- | --- | ---: | ---: | ---: |
| AURI | `last_value` | 2.238 | 36.714 | 44.152 |
| PN | `last_value` | 2.000 | 36.786 | 44.161 |
| TB | `last_value` | 2.000 | 36.929 | 44.339 |
| COVID | `last_value` | 2.286 | 37.000 | 44.343 |

Errors are posts per day. ETS had worse validation MAE (4.234–4.405) than the selected last-value baselines (2.000–2.286). ETS test MAE was 31.807–32.543, but those later outcomes did not change selection. The large validation-to-test deterioration remains a limitation of this corpus. These figures do not establish prospective outbreak performance; the source experiment also used a classifier trained after the observation period.

The measured full-history Python request took **0.159 seconds** for four 91-day histories. A separate four-disease, 366-day synthetic trend/seasonality request took **0.800 seconds**, selecting ETS for all four histories. These are single local measurements excluding startup and HTTP, rather than a latency guarantee. Environment and numerical-library versions are recorded in [config.json](config.json).

The [comparison chart](statistical_comparison.svg), [metrics](metrics.csv), and [test predictions](predictions.csv) expose all candidates. `forecast.json` is a separate, unscored seven-day demonstration selected again on all 91 days; its models may differ from the frozen test selections. `surges.json` records threshold details for each selected test-week forecast.

Reproduce from the repository root:

```sh
.venv/bin/python -m healthph_forecasting.evaluation \
  --input reports/forecasting/20261028T062743Z_7ad49ebb/daily_series.csv \
  --output-dir /tmp/healthph-outbreak-benchmark
```

The statistical comparison cell in `notebooks/07_time_series_forecasting.ipynb` was also executed independently against the saved daily series to verify its table and PNG/SVG exports.
