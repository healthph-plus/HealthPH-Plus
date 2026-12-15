
# 🏥 HealthPH+

**HealthPH+** is an AI-powered, multilingual public health surveillance system designed to detect disease signals, track misinformation, and analyze public sentiment using social media and participatory data across the Philippines.

It builds upon the original HealthPH initiative by integrating **multilingual NLP**, **machine learning**, and **real-time analytics** to support early outbreak detection and data-driven public health decision-making.

---

## 🚀 Overview

HealthPH+ leverages informal data sources such as social media posts, community reports, and environmental data to enhance traditional disease surveillance systems.

Key capabilities include:

- 🌐 Multilingual NLP (Filipino, Cebuano, Ilocano, Hiligaynon, English)
- 📊 Real-time disease surveillance and outbreak detection
- 🧠 AI-based sentiment analysis and misinformation tracking
- 🗺️ Geospatial visualization and heatmaps
- 📱 Web dashboard and mobile reporting application
- 📈 Time-series forecasting for outbreak prediction

The system aligns with the **One Health framework**, integrating human, environmental, and community data for holistic health monitoring.

---

## 🧠 Core Features

### 1. Data Pipeline
- Multi-source ingestion (Twitter/X, Facebook, Reddit, TikTok)
- Data cleaning, normalization, and language detection
- Multilingual annotation for:
  - Symptoms
  - Diseases
  - Sentiment
  - Misinformation

### 2. NLP & AI Models
- Transformer-based models (mBERT, XLM-R)
- Keyword-based symptom extraction
- Sentiment classification
- Misinformation detection
- Multilabel disease classification

### 3. Analytics & Visualization
- Outbreak heatmaps
- Sentiment trend analysis
- Misinformation hotspot tracking
- Model explainability (SHAP, LIME)

### 4. Applications
- **Web Dashboard** for analysts and policymakers
- **Mobile App** for citizen reporting and health literacy

---

## ⚙️ Tech Stack

- **App backend:** JavaScript
- **Disease inference service:** Python / FastAPI
- **Frontend:** ReactJS
- **Database:** MongoDB
- **ML/NLP:** Python, PyTorch
- **Visualization:** 
- **Mobile:** Flutter / Swift

---

## 📊 Data Sources

- Social Media Platforms:
  - Twitter/X
  - Facebook
  - Reddit
  - TikTok
  - Threads
- Community Reports
- Environmental Data:
  - Weather
  - Air Quality

---

## 🎯 Objectives

HealthPH+ aims to:

- Improve early detection of disease outbreaks
- Enhance multilingual public health surveillance
- Reduce misinformation spread
- Support data-driven decision-making for DOH and LGUs
- Increase inclusivity for underserved linguistic communities

---

## 🌍 Impact

- **Public Health:** Faster outbreak response and improved surveillance
- **Social:** Increased trust and community engagement
- **Economic:** Reduced healthcare costs through early intervention
- **Technological:** Advancement of AI in low-resource languages

---

## 🤝 Partners

- Department of Health (DOH)
- DOST-PCHRD
- Local Government Units (LGUs)
- Philippine Statistics Authority (PSA)
- Academic institutions across the Philippines

---

## 📌 Future Work

- Collect more data for  Ilocano and Hiligaynon
- Update model weights using updated dataset
- Integrate sentiment analysis for outbreak detection

---

## 💻 Initialization

1. Initialize virtual environment using ``` python -m venv .venv ```
2. Activate venv using ``` source .venv/bin/activate```
3. Install dependencies using ```pip install -r requirements.txt```

### Disease detection integration

The standalone service, JavaScript client, tests, and documentation are in
[`disease-detection-service/`](disease-detection-service/README.md). Share that folder
with backend developers and follow its README for setup and usage. Run service
commands from inside that folder. See its [integration guide](disease-detection-service/docs/disease_inference.md)
for the full API contract and validation instructions.

### XLM-RoBERTa disease detection integration

The standalone XLM-RoBERTa predictor, HTTP API, JavaScript client, and export
workflow are in [`xlmr-disease-detection-service/`](xlmr-disease-detection-service/README.md).
Share the entire folder, including its Git-ignored `model/` bundle. It uses the
same disease API contract as ELECTRA on its own default port, **8003**. The initial
bundle is run `full_20261022T064326Z_fa1cd053`. Training is available through the
standalone command below or `notebooks/06_xlm_roberta_disease.ipynb`; the notebook's
optional final export cell and the service's export command prepare complete model updates.

### Choose training and test posts

The training notebooks read their inputs directly from `data/training_data/`.

| Notebooks | Default CSV | Split |
|---|---|---|
| 01, 02, 06 · Disease | [gold_standard.csv](data/training_data/gold_standard.csv) | Each notebook applies its own duplicate handling and multilabel stratification. |
| 05, 09 · Sentiment | [synthetic_sentiment_v1.csv](data/training_data/synthetic_sentiment_v1.csv) | The CSV assigns 3,500 training, 750 validation and 750 test posts. |
| 10 · Regional language | [synthetic_sentiment_v1.csv](data/training_data/synthetic_sentiment_v1.csv) | The notebook keeps the supplied family splits and adds public language corpora. |
| 11 · Misinformation | [synthetic_misinformation_v1.csv](data/training_data/synthetic_misinformation_v1.csv) | The CSV assigns 70 training, 15 validation and 15 test claim families. |

#### Using the consolidated dataset

[The shared CSV](data/training_data/gold_standard_final.csv) contains 11,639 posts
with disease, sentiment and misinformation labels. It has no assigned partitions.
The [annotation notes](docs/project_state_summary.md#training-and-annotation-data)
identify the machine-assisted labels. Review held-out labels independently before
using evaluation scores.

To choose a test set, put one post `id` per line in `test_ids.txt`. From the
repository root, the following returns two data frames without changing the CSV.

```python
from pathlib import Path
from healthph_plus.training_data import DEFAULT_DATASET_PATH, load_training_data, split_training_data

posts, _ = load_training_data(DEFAULT_DATASET_PATH, "disease")
test_ids = Path("test_ids.txt").read_text(encoding="utf-8-sig").splitlines()
parts = split_training_data(posts, test_ids=test_ids)
train, test = parts["train"], parts["test"]
```

Selecting a synthetic post holds out its entire family. Posts with blank
`family_id` are independent. The helper defaults to a train/test split and accepts
`validation_size` when needed. The classifier notebooks default to their
standalone corpora. To use the shared CSV, point `DATA_PATH` (01), the single
`DATASET_SPECS` entry (02), or `DATASET_PATH` (05, 06, 09, 11) to
`data/training_data/gold_standard_final.csv` under `ROOT_DIR`. Set `TEST_IDS`
to your list of IDs. The disease commands accept `--test-ids test_ids.txt`. Training
workflows reserve validation data from the remaining posts. Without an ID list,
the seed and fractions control the split at runtime. Fractions apply to groups,
so the row counts may vary.

### Disease model training commands

Both disease services support offline fine-tuning from their local model bundles.
In this checkout, both trainers default to the disease labels in
`data/training_data/gold_standard_final.csv`. Install `requirements-training.txt`
in the selected service folder and run its training command.

```sh
# Inside disease-detection-service/
python -m healthph_plus.train --output-dir training-runs/my-run

# Inside xlmr-disease-detection-service/
python -m healthph_xlmr.train --output-dir training-runs/my-run
```

For a copied service, pass `--data /path/to/gold_standard_final.csv` and keep the
manifest beside the CSV. Explicit legacy inputs use `post` and `annotate`, with
binary label lists in AURI, PN, TB, COVID order. The trainers deduplicate legacy
annotations and stratify them into reproducible splits. Both commands select
checkpoints and thresholds on validation data, evaluate the held-out test split,
and verify the saved bundle reloads. `--validate-only` checks the training data.
`--help` lists epochs, batch size, learning rate, device, and other options.
Conflicting duplicate annotations fail by default; `--conflict-policy exclude`
explicitly excludes and audits entire conflict groups in the current research CSVs.
Training writes a new bundle and reports without replacing the running service's
model. See each service README for setup, data requirements, and model activation.

The canonical runtime is [`healthph_disease_training/`](healthph_disease_training/).
After editing it, refresh the generated copies in both standalone services with
`python -m healthph_disease_training.vendor`. Run the offline training checks with
`.venv/bin/python -m pytest tests/test_disease_training.py -q`.

---

### Keyword symptom extraction

Both disease services now extract symptoms from
[`docs/keywords/keywords_master.csv`](docs/keywords/keywords_master.csv) using
case-insensitive keyword matching. No symptom NLP model or training is required.
Responses include exact matched text, source offsets, optional English names,
and simple rule-based negation alongside the existing disease predictions.
See the [keyword workflow](healthph_symptoms/KEYWORD_WORKFLOW.md) for usage,
custom keyword lists, and standalone exports. Try the
[keyword notebook](notebooks/08_symptom_keywords.ipynb) for a runnable example.

### Language detection integration

The reusable Python module, HTTP API, FastText models, and JavaScript client are in
[`language-detection-service/`](language-detection-service/README.md). Share the
entire folder, including its Git-ignored models, with developers. The preprocessing
notebook uses this same module for cleaning and language detection.

### Sentiment analysis integration

The XLM-RoBERTa inference module, HTTP API, JavaScript client, and handoff
instructions are in [`sentiment-analysis-service/`](sentiment-analysis-service/README.md).
Share the entire folder, including its Git-ignored `model/` bundle, with backend
developers.

For training and evaluation, run
[`notebooks/09_binary_sentiment_xlmr.ipynb`](notebooks/09_binary_sentiment_xlmr.ipynb)
with the project `.venv` kernel. It compares XLM-RoBERTa-base with TF-IDF on the
synthetic sentiment corpus by default. The shared dataset supports manual test selection.
`RUN_XLMR=False` runs only the baseline. Offline loading is enabled by default
and reuses the pretrained project cache when available; set
`LOCAL_FILES_ONLY=False` for an initial download on a new machine. Models,
validation-tuned thresholds, and evaluation reports are saved under
`artifacts/binary_sentiment/<run_id>/xlmr/` and `tfidf_logreg/`. Use the service's
export command with the completed run's `xlmr/` directory to update the model.

### Misinformation detection integration

The standalone XLM-RoBERTa service provides a Python predictor, HTTP API on
port **8005**, and JavaScript client. Share the service folder with its exported
`model/` bundle. [Misinformation service setup and handoff](misinformation-detection-service/README.md)

The notebook compares XLM-RoBERTa with TF-IDF on family-disjoint splits of the selected corpus
and saves the validation thresholds under `artifacts/misinformation/<run_id>/`.
[Misinformation training notebook](notebooks/11_misinformation_xlmr.ipynb)

### Model performance reports

The ELECTRA, classic multilabel, mBERT sentiment, and XLM-RoBERTa notebooks use
shared reporting utilities in [`healthph_plus/model_reporting.py`](healthph_plus/model_reporting.py).
Run the notebooks with the project kernel from the repository root or `notebooks/`.
Figures appear inline and are exported as **300-DPI PNG and SVG**, alongside CSV
and JSON source tables in each model's report directory.

Transformer dashboards refresh at each validation event and include full-training-set
and validation accuracy, F1, precision, recall, and loss, plus learning rate. The
extra training evaluation adds runtime each epoch. Optimization loss is displayed
separately from evaluation-mode loss; weighted losses retain their objective names.
Checkpoint selection and early stopping use validation metrics only. Training
curves use threshold 0.5; final evaluations use the recorded validation-selected
thresholds. Disease accuracy means **exact match across all four labels**.

Classic models record Optuna trial metrics, best-so-far validation F1, final
train/validation/test scores, and unweighted probability log loss. Trials represent
independent fits rather than training epochs. Fresh detailed artifacts live under
`reports/classic_multilabel/runs/<run_id>/<model>/`; the existing summary CSV points
to those directories so analysis does not combine older files with a newer run.

All models export validation/test confusion matrices in raw-count and
row-normalized views. Cell annotations include counts and percentages within the
actual class, with `N/A` for missing classes. Per-label scores include support;
precision–recall and validation threshold/F1 plots accompany the matrices.
Inference demos display scores, decision thresholds, and warmed inference time
without changing prediction return formats. Unlabeled demos have no accuracy/F1
or loss because those measurements require ground truth.

To redraw an existing experiment without training or loading model weights,
explicitly select its report directory:

```bash
.venv/bin/python -m healthph_plus.render_model_reports \
  --report-dir artifacts/disease_xlmr/full_20261022T064326Z_fa1cd053/reports \
  --model-name XLM-RoBERTa --task multilabel
```

For sentiment use `--task binary`. For historical ELECTRA reports use
`--report-dir reports/poc_transformers --model-name electra_local_finetuned`.
For older classic reports select `--report-dir reports/classic_multilabel` and the
exact model name, such as `BinaryRelevance_LogReg`. Outputs default to the selected
directory's `visualizations/`; `--output-dir` selects another destination.
Missing historical training accuracy/F1 is labeled unavailable. No historical
training metrics or thresholds are reconstructed from unrelated artifacts.

Run the focused offline checks with:

```bash
.venv/bin/python -m pytest tests/test_model_reporting.py tests/test_training_monitor.py tests/test_classic_reporting.py -q
```

### Daily disease-post forecasting prototype

Run [`notebooks/07_time_series_forecasting.ipynb`](notebooks/07_time_series_forecasting.ipynb)
with the project `.venv` kernel from the repository root or `notebooks/`. It uses
the timestamped processed corpus and the complete local XLM-RoBERTa bundle in
`xlmr-disease-detection-service/model/`, explicitly pinned to
`full_20261022T064326Z_fa1cd053`. Use the disease service's inference dependencies
when preparing a new environment; no running HTTP service or retraining is needed.

The default experiment covers September 1–November 30, 2025 in Asia/Manila time.
It forecasts daily AURI, pneumonia, TB, and COVID post counts seven days ahead,
comparing zero, last-value, previous-week, and trailing-week-mean baselines. Three
weekly validation folds select each disease's model; two later weekly test folds
measure held-out error. The final December 1–7 forecast is a historical
demonstration, with unknown actuals preserved in its exports.

Reusable preparation, inference caching, aggregation, evaluation, and reporting
live in `healthph_plus/forecast_data.py`, `healthph_plus/forecasting.py`, and
`healthph_plus/forecast_reporting.py`. Completed prediction batches are cached
under `artifacts/forecasting/`; model versions and normalized-text hashes prevent
reuse across changed models or inputs. Isolated runs export audits, fingerprints,
labeled post IDs, daily counts, MAE/RMSE tables, predictions, and PNG/SVG charts
under `reports/forecasting/<run_id>/`. Reports exclude raw and cleaned post text.

These forecasts describe the sampled corpus. Collection gaps and changing keyword
searches are not zero disease activity. Days without eligible posts remain
unavailable and stop evaluation. The frozen classifier was trained after the
demonstration period without a chronological training cutoff; this experiment
does not establish prospective outbreak-prediction performance.

Run the focused offline checks without loading classifier weights:

```bash
.venv/bin/python -m pytest tests/test_forecast_data.py tests/test_forecasting.py tests/test_forecast_reporting.py -q
```

### Standalone outbreak forecasting

The reusable `healthph_forecasting` package and standalone
[`outbreak-forecasting-service/`](outbreak-forecasting-service/README.md) accept
77–366 daily aggregate observations per disease and forecast seven days ahead.
The service compares four baselines, damped weekly ETS, and Prophet using three
chronological validation weeks per disease. By default it refits the winner and
returns seven predicted daily post counts and a weekly surge flag. Use
`OutbreakForecaster().forecast(observations, model="prophet")` in Python or
`client.forecast(observations, { model: "prophet" })` in JavaScript to request
Prophet for every supplied disease. The HTTP endpoint accepts the same optional
`model` field and defaults to port **8004**. Deploy the updated client and service
together so the client recognizes Prophet in the candidate metrics.

Edit the canonical `healthph_forecasting/` package and refresh the standalone
runtime with `python -m healthph_forecasting.vendor`. The forecasting notebook's
separate statistical comparison uses the same runtime. Forecasts remain sampled
post signals; see the service README for aggregation requirements and limits.
The [initial benchmark report](reports/outbreak_forecasting/20261111_initial/README.md)
records held-out errors, ETS comparisons, and measured request latency.

Run the focused checks from the repository root:

```sh
.venv/bin/python -m pytest tests/test_outbreak_handoff.py outbreak-forecasting-service/tests -q
node --test outbreak-forecasting-service/tests/outbreak-client.test.mjs
```

### Prophet forecasting research comparison

The optional Prophet section at the end of
[`notebooks/07_time_series_forecasting.ipynb`](notebooks/07_time_series_forecasting.ipynb)
runs independently from the earlier cells. It reads the saved September–November
2025 daily aggregates directly; it does not load posts or disease-model weights.
It compares Prophet with the four existing baselines and weekly ETS, using the
same 56 initial training days, three validation weeks, and two test weeks.
Validation selects each disease's model before testing; the unscored December
1–7 demonstration refits that frozen winner on all 91 observed days.

Install the shared forecasting dependencies and run the comparison from the
repository root with a new output directory for each run.

```sh
.venv/bin/python -m pip install -r requirements-forecasting-research.txt
.venv/bin/python -m healthph_plus.prophet_forecasting \
  --input reports/forecasting/20261028T062743Z_7ad49ebb/daily_series.csv \
  --output-dir reports/forecasting/prophet/my-run
```

Prophet uses fixed linear growth and additive weekly seasonality, with no yearly
or daily seasonality, holidays, additional regressors, or uncertainty sampling.
The seed is 42. Negative predictions are clipped to zero; fractional counts are
retained. Prophet failures produce diagnostics and incomplete scores, never
substitute baseline predictions under Prophet's name. Existing ETS fallbacks
retain their `used_model` and `fallback_days` fields. CLI exit code **2** means the
exported comparison is incomplete; missing dependencies stop the run with setup
instructions.

Each run exports CSV/JSON metrics, held-out predictions, Prophet validation
predictions, fold dates, frozen selections, fit timings, an unscored forecast,
input and source hashes, package versions, a report, and 300-DPI PNG/SVG charts.
The comparison and standalone API share the same Prophet model. The research
demonstration refits the validation winner selected before testing. The API
selects from the latest 21 days supplied with each request. Errors are measured
in sampled posts per day.

Validation through November 16 selected `last_value` for all four diseases.
On the next two weeks, Prophet's RMSE ranged from 25.04 to 25.48 sampled posts
per day across diseases, compared with 44.15 to 44.34 for `last_value`.
With all 91 days through November 30 available, the service selected Prophet
for all four unscored forecasts for December 1–7.
[Completed Prophet comparison](reports/forecasting/prophet/20261119_initial/README.md)

Run research and forecasting regression checks with:

```sh
.venv/bin/python -m pytest --import-mode=importlib tests/test_prophet_forecasting.py tests/test_forecasting.py tests/test_forecast_data.py tests/test_forecast_reporting.py tests/test_outbreak_handoff.py outbreak-forecasting-service/tests -q
```

## 📄 License

This project is part of a DOST-funded research initiative. Licensing and usage terms will be defined upon release.
