# HealthPH+ misinformation detection

This standalone CPU service runs the XLM-RoBERTa model from
`notebooks/11_misinformation_xlmr.ipynb`. It classifies assertions or endorsements
of misleading respiratory-health claims as `misinformation` (1). The
`not_misinformation` class (0) includes factual posts, genuine questions, neutral
mentions, and debunks. The training and evaluation corpus contains synthetic
posts in English, Filipino, Cebuano, Ilocano, and Hiligaynon. Use model predictions
to flag posts for review.

## Run the service

Run these commands from `misinformation-detection-service/`. The pinned runtime
was verified on Python 3.14.6 and macOS arm64.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-inference.txt
python -m healthph_misinformation.api
```

The API listens on `http://127.0.0.1:8005`, with interactive docs at `/docs`.
Use `--host` or `--port` to change the address. One worker loads and warms up the
model at startup. Inference uses local assets on CPU.

The service looks for its `model/` bundle relative to the service folder. Set
`HEALTHPH_MISINFORMATION_ARTIFACT_DIR` to use a different bundle or a completed
notebook run. For handoff, copy this folder with its Git-ignored `model/` bundle.
For a code-only checkout, export a bundle first.

## HTTP API

```sh
curl http://127.0.0.1:8005/v1/misinformation/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"Can pneumonia affect just one lung?"}'
```

| Endpoint | Request and result |
| --- | --- |
| `POST /v1/misinformation/predict` | `{"text":"..."}` returns one prediction |
| `POST /v1/misinformation/predict-batch` | `{"texts":["...","..."]}` returns `{"results":[...]}` in input order |
| `GET /health/live` | `{"status":"ok"}` |
| `GET /health/ready` | `{"status":"ready","model_version":"sha256:..."}` after warmup |

Each prediction contains these fields.

| Field | Meaning |
| --- | --- |
| `predicted_label` | `0` for `not_misinformation` or `1` for `misinformation` |
| `predicted_label_name` | Label name |
| `misinformation_probability` | Softmax probability for class `1` |
| `threshold_used` | Validation threshold saved in `thresholds.json` |
| `model_version` | SHA-256 identifier for the model, tokenizer, and inference settings |

The service assigns class `1` when the probability is at least the saved
threshold. It collapses and trims whitespace, preserves casing, punctuation, and
Unicode, and truncates to the saved token limit (128 for the initial bundle).

Send 1–32 nonblank strings per batch, with up to 10,000 characters each.
Invalid input or extra request fields return HTTP `422` and reject the entire
batch. HTTP `503` means the model is unavailable. HTTP `500` means inference
failed.

## Python module

Run from this folder or add it to `PYTHONPATH`.

```python
from healthph_misinformation import MisinformationPredictor

predictor = MisinformationPredictor()
result = predictor.predict("Can pneumonia affect just one lung?")
results = predictor.predict_many(["May tanong po ako tungkol sa TB.", "Ask the clinic po."])
```

Create one predictor and reuse it. Pass `artifact_dir` to override the
environment variable or default path. Python calls apply the same input limits
and raise `ValueError` for invalid input.

## JavaScript client

Import `examples/misinformation-client.mjs` into the backend with Node.js 24.

```js
import { createMisinformationClient } from './examples/misinformation-client.mjs';

const client = createMisinformationClient();
const result = await client.predict('Can pneumonia affect just one lung?');
const { results } = await client.predictBatch(['May tanong po ako tungkol sa TB.', 'Ask the clinic po.']);
```

Set `HEALTHPH_MISINFORMATION_URL` or pass `serviceUrl` to change the URL. The
default timeout is 30 seconds and can be set with `timeoutMs`. The client throws
errors with codes `HTTP_ERROR`, `TIMEOUT`, `CONNECTION_ERROR`, or `INVALID_RESPONSE`.

## Export a bundle

Run the misinformation notebook in `full` mode, then pass the completed run's
root directory to the exporter. The initial bundle uses run `20261214T015105Z_e3db33d5`.

```sh
python -m healthph_misinformation.export \
  ../artifacts/misinformation/20261214T015105Z_e3db33d5
```

The export copies `run_config.json`, `thresholds.json`, and the weights, model
configuration, and tokenizer files under `xlmr/model/`. It runs a prediction on
the staged bundle before making it available. To activate a newer run, export
it to a fresh `--target-dir`, set `HEALTHPH_MISINFORMATION_ARTIFACT_DIR` to that
directory, and restart the service. Check `/health/ready` for the active version.

## Tests

```sh
python -m pip install -r requirements-test.txt
python -m pytest
```

The tests use a small local XLM-RoBERTa fixture to check notebook artifact loading,
export, threshold handling, and HTTP input validation.
