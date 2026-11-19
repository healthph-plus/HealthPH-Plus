# Prophet retrospective comparison

Experiment status: **complete**.

Selection uses three validation weeks; test errors use two later weekly origins. The final demonstration refits the validation-frozen winner. Errors are posts per day.

| Disease | Candidate | Validation MAE | Test MAE | Test RMSE | Selected | Test status |
| --- | --- | ---: | ---: | ---: | --- | --- |
| AURI | last_value | 2.238 | 36.714 | 44.152 | yes | complete |
| AURI | zero | 4.190 | 22.929 | 30.502 |  | complete |
| AURI | ets_add_damped_weekly | 4.322 | 31.807 | 39.248 |  | complete |
| AURI | mean_7 | 4.571 | 15.796 | 25.894 |  | complete |
| AURI | seasonal_naive_7 | 5.429 | 24.714 | 33.091 |  | complete |
| PN | last_value | 2.000 | 36.786 | 44.161 | yes | complete |
| PN | zero | 4.095 | 22.429 | 29.955 |  | complete |
| PN | ets_add_damped_weekly | 4.234 | 32.235 | 39.621 |  | complete |
| PN | mean_7 | 4.401 | 15.480 | 25.558 |  | complete |
| PN | seasonal_naive_7 | 5.190 | 24.214 | 32.482 |  | complete |
| TB | last_value | 2.000 | 36.929 | 44.339 | yes | complete |
| TB | zero | 4.095 | 22.286 | 29.878 |  | complete |
| TB | ets_add_damped_weekly | 4.283 | 32.411 | 39.827 |  | complete |
| TB | mean_7 | 4.401 | 15.622 | 25.614 |  | complete |
| TB | seasonal_naive_7 | 5.190 | 24.214 | 32.570 |  | complete |
| COVID | last_value | 2.286 | 37.000 | 44.343 | yes | complete |
| COVID | zero | 4.048 | 22.214 | 29.870 |  | complete |
| COVID | ets_add_damped_weekly | 4.405 | 32.543 | 39.913 |  | complete |
| COVID | mean_7 | 4.531 | 15.643 | 25.594 |  | complete |
| COVID | seasonal_naive_7 | 5.333 | 24.357 | 32.620 |  | complete |
| AURI | prophet | 4.794 | 14.764 | 25.476 |  | complete |
| PN | prophet | 4.670 | 14.503 | 25.036 |  | complete |
| TB | prophet | 4.635 | 14.381 | 25.048 |  | complete |
| COVID | prophet | 4.693 | 14.500 | 25.086 |  | complete |

Validation selected Prophet for 0 of 4 disease series. Prophet's held-out MAE was lower compared with the validation-selected baseline/ETS candidate for AURI, PN, TB, COVID. 

Prophet is evaluated with one fixed configuration; it is not required to win. Incomplete Prophet folds have null aggregate scores; ETS baseline substitutions are identified by `used_model` and `fallback_days`.

Retrospective sampled disease-labeled post counts, not clinical cases or outbreak probabilities. Collection scope and source composition vary. For the default aggregate source, the classifier was trained after the observation period without a chronological cutoff; this is not prospective outbreak validation. Highly overlapping disease labels in that corpus require classifier review.

See [configuration and provenance](config.json), [metrics](metrics.csv), [predictions](predictions.csv), [diagnostics](diagnostics.json), and [fit timings](fit_timings.csv).

![Model errors](model_comparison.svg)

![Held-out forecasts](held_out_forecasts.svg)
