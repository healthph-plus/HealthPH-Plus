# HealthPH+ outbreak forecasting

Standalone CPU forecasting for the JavaScript HealthPH+ backend. Forecasts cover
the next seven days of sampled disease-labeled **post counts**, with a weekly
surge heuristic for analyst review. Supported labels are `AURI`, `PN`, `TB`,
and `COVID`. Predictions are fractional expected counts, rather than confirmed
case counts or outbreak probabilities.

## Share and run

Share this entire folder. No research checkout, NLP models, training datasets,
credentials, or external services are required. Exclude `.venv/`, caches, and
generated benchmark runs. Run commands from this folder:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-inference.txt
python -m healthph_forecasting.api
```

The default address is `http://127.0.0.1:8004`; OpenAPI documentation is at `/docs`.
Use `--host` and `--port` to change the binding. The runtime uses one worker and
serializes model fitting across requests. Each request selects and refits its own
models; no fitted model or observation history is retained. Installation needs
package-index access; serving needs no network access to upstream data or models.
The pinned environment is Python 3.14.6 on macOS arm64.

## HTTP contract

| Endpoint | Behavior |
| --- | --- |
| `POST /v1/outbreak/forecast` | Accepts `{"observations": [...]}` and returns seven predictions per supplied disease. |
| `GET /health/live` | Returns `{"status":"ok"}`. |
| `GET /health/ready` | Returns `status: "ready"` and `forecast_version` after dependency initialization. |

Each observation contains exactly these fields:

```json
{"date":"2025-09-01","disease_label":"AURI","post_count":3,"eligible_post_count":100}
```

Supply 77–366 consecutive days for each of one to four diseases. All supplied
diseases must cover the same calendar dates. Rows may arrive in any order. Dates
are `YYYY-MM-DD` completed calendar days **before today in Asia/Manila**; today
and future dates are rejected. Historical requests are allowed and their origin
remains the last supplied date.

Counts must be JSON integers between zero and JavaScript's maximum safe integer
(`9007199254740991`); strings, booleans, floats, and missing counts are rejected.
Eligible counts must be positive, identical across diseases on each date, and at
least the individual disease count. Counts across disease labels may sum above
the eligible total because labels are independent. Duplicate date/label rows,
missing days, extra fields, unsupported labels, and misaligned calendars produce
HTTP **422**. No interpolation, rounding, or automatic window truncation occurs.

Generate a valid synthetic request, then call the service:

```sh
python examples/make_request.py --output request.json
curl --fail-with-body http://127.0.0.1:8004/v1/outbreak/forecast \
  -H 'Content-Type: application/json' --data-binary @request.json
```

Use `--csv /path/to/daily_series.csv` to convert a backend export instead.
The response has `origin_date`, `timezone`, `horizon_days: 7`, `history_days`,
`forecast_version`, `input_fingerprint`, and `results`. Each disease result has:

| Field | Meaning |
| --- | --- |
| `disease_label`, `model` | Supplied label and the model actually used after any fallback. |
| `validation_mae`, `validation_rmse` | Selected model's chronological validation errors, in posts per day. |
| `candidate_metrics` | Valid candidates ranked by MAE, RMSE, then fixed model order; each has 21 validation targets. |
| `forecast` | Seven `{date, predicted_post_count}` entries after the origin. |
| `surge` | Flag, historical weekly totals, mean, sample standard deviation, threshold, predicted weekly total, and rule identifier. |
| `diagnostics` | ETS exclusion/fallback codes with stage and reason. |

`forecast_version` fingerprints the bundled runtime source and numerical-library
versions; it identifies the forecasting implementation, rather than a saved
trained model. `input_fingerprint` hashes canonically sorted observations,
including eligible counts. Row reordering preserves both fingerprints. Record
these fields with results for reproducibility. HTTP **503** means unavailable;
HTTP **500** means an unexpected forecasting failure. Never convert service errors
into a successful zero forecast or an absent surge.

## Models and surge rule

Candidates, in tie order: `zero`, `last_value`, `seasonal_naive_7`, `mean_7`,
`ets_add_damped_weekly`. ETS uses statsmodels 0.15.0 with additive error, damped
additive trend, additive seven-day seasonality, estimated initialization, and
up to 1,000 optimizer iterations. See the
[official ETS documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.exponential_smoothing.ets.ETSModel.html).

The latest 21 days form three consecutive seven-day validation folds. The first
origin has at least 56 training days; each later origin expands its training
history by seven observed days. No forecast uses target-week actuals. Rank by
pooled validation MAE, then RMSE, then candidate order; refit the selected model
on all supplied observations. Negative predictions are clipped to zero before
scoring and serving; fractional values are retained.

ETS is excluded if any validation history is constant, fitting/convergence fails,
or predictions are invalid/nonfinite. If a selected ETS model fails its final
refit, use the best validated baseline. `ETS_EXCLUDED` and `ETS_REFIT_FALLBACK`
diagnostics expose these decisions. Unexpected programming errors remain failures.

For each disease, split the latest 56 observed days into eight nonoverlapping
seven-day blocks, ending at the forecast origin. Compute each block's post total.
With their mean `m` and **sample** standard deviation `s` (`ddof=1`), the flag is:

```text
predicted_week_total > m + 2*s
```

Equality does not trigger a flag. Constant and zero histories work without
division by zero. This is a project heuristic for sampled post signals, with
no claimed probability, calibrated false-alarm rate, or clinical interpretation.
The eligible counts validate coverage; they are not forecast covariates or a
normalization adjustment. Collection volume, source mix, or classifier changes can
therefore affect forecasts and alerts.

## Backend integration

The backend owns database queries, deduplication, aggregation, persistence, access
control, and any scheduling. Count each durable `(source, external_post_id)` once
per disease, using original posting time converted to Asia/Manila. Keep collection
scope and classifier version/thresholds consistent across the history.

`eligible_post_count` includes **all successfully classified eligible posts**,
including those with no positive disease labels. Counting only rows in
`post_disease_labels` cannot establish that denominator or completed analysis.
Use upstream analysis-completion records. An observed disease zero is valid only
when eligible posts were successfully analyzed. Gaps and failed analyses remain
unavailable and must be corrected upstream before requesting a forecast. Positive
eligible counts alone do not prove complete or representative collection.

Browser clients should call your backend. This service is intended for a private
interface and does not add public ingress or authentication.

Use Node.js 24 and the dependency-free ESM client:

```js
import { createOutbreakClient } from './examples/outbreak-client.mjs';

const client = createOutbreakClient();
const result = await client.forecast(dailyObservations);
console.log(result.origin_date, result.results[0].forecast, result.results[0].surge);
```

Set `HEALTHPH_OUTBREAK_URL`, or pass `serviceUrl`. The default timeout is 30 seconds,
covering headers and body; pass `timeoutMs` to override it. The client checks model
metadata, dates, disease labels, validation metrics, weekly arithmetic, and flag
consistency. It does not retry requests. Errors expose `HTTP_ERROR`, `TIMEOUT`,
`CONNECTION_ERROR`, or `INVALID_RESPONSE`, with status and details where available.

```sh
node examples/outbreak-client.mjs request.json
```

Python callers can use records directly, or a pandas DataFrame with the same
columns (naive midnight Timestamp dates from the research aggregator are accepted):

```python
from healthph_forecasting import OutbreakForecaster

forecaster = OutbreakForecaster()
result = forecaster.forecast(observations)
```

Invalid Python inputs raise `ValueError`. The class retains no request data and
can be reused. All package paths resolve independently of the working directory.

## Tests and offline benchmark

```sh
python -m pip install -r requirements-test.txt
python -m pytest -q
node --test tests/outbreak-client.test.mjs
HEALTHPH_TEST_REAL_SERVICE=1 node --test tests/outbreak-client.test.mjs
```

The final command includes a real HTTP check against a running service. The
helper `python tests/run_http_integration.py` can start a temporary service, run
all JavaScript checks including HTTP integration, and stop it automatically.
Pass `--node /path/to/node` when Node is not on `PATH`. The
repository's `tests/test_outbreak_handoff.py` separately verifies vendored parity
and forecasts from a copied folder outside the research checkout.

Benchmark a 91-day daily aggregate CSV without a notebook or disease weights:

```sh
python -m healthph_forecasting.evaluation \
  --input /path/to/daily_series.csv --output-dir benchmark-runs/my-run
```

The benchmark selects with 56 training days and three validation weeks, freezes
model identities, then scores two held-out weeks. Earlier test-week actuals may
enter the next origin's training history. It exports CSV/JSON metrics, test
predictions, selections, surge details, diagnostics, versioned configuration, a
separate unscored full-history forecast, and measured Python request latency.
ETS test-fit fallback is recorded with `used_model` and `fallback_days`; its
candidate identity remains frozen. Latency excludes process startup and HTTP.

## Maintaining the shared source

In the research repository, edit canonical `healthph_forecasting/`, then run:

```sh
python -m healthph_forecasting.vendor
```

The service's `healthph_forecasting/` is generated; do not edit it directly.
No model bundle needs to be exported or transferred after fitting.
