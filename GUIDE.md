# Support Ticket Triage

Predict support-ticket priority and resolution time from ticket text and metadata, then inspect the factors behind each prediction. The project combines a training pipeline, a Flask API, and a Streamlit interface.

**Python · XGBoost · SHAP · Flask · Streamlit · PySpark · Docker**

[Live demo](https://richithareddyy-ticket-triage.streamlit.app) · [Quick start](#quick-start) · [Results](#results) · [API](#api) · [Tests](#tests)

## What it does

- Classifies priority as Low, Medium, High, or Critical.
- Estimates resolution time in hours and flags predictions that exceed the configured SLA target.
- Explains individual predictions with SHAP contributions and text signals.
- Compares linear models, Random Forest, and XGBoost.
- Includes local, Docker, and AWS deployment workflows.

**Data scope:** The served models and the results in this guide use synthetic support tickets. They describe this generated dataset and are not evidence of performance on a real support queue. A separate evaluation on real Apache Jira bug reports is in the [README](README.md#main-result-real-data-check).

## Real-data check (Apache Jira)

The headline table for this evaluation is in the [README](README.md#main-result-real-data-check).

In plain terms, always guessing the majority class gets higher priority accuracy than the model (74.6% against 71.5%). The resolution-time model does not beat the text-only baseline on MAE (867 hours each), and while it beats the median baseline on MAE (867 against 916 hours), it loses to it on median error (508 against 374 hours).

These are bug reports, not customer-support tickets. Jira has no customer tier or channel, so those fields are `unknown`. The population is issues whose type is Bug today, minus any that became Bugs more than 15 minutes after filing, 245 dated before 2005 (including impossible dates) and 29 whose priority 14 days after filing has no match among the four levels; issues filed as bugs and later re-typed are missing. Per-year results are in the [rolling metrics](artifacts/jira_temporal/metrics.json); `make jira train-jira` downloads the tracker again and reruns the evaluation; the results come from a snapshot taken on 2026-11-16 that is not in the repository, so a new download will not match them exactly. The hosted demo still uses the synthetic model.

### How it was evaluated

This is a forward-in-time evaluation with inputs rebuilt as filed, apart from the exceptions listed under Inputs:

- **Inputs** are the summary, description, component and attachments as they stood 15 minutes after filing, rebuilt from each issue's changelog, plus project, filing time and the reporter's bug count in this dataset over the previous 30 days. Descriptions are cut to 4,000 characters, and a bug with several components keeps only the first by name. Two inputs are not rebuilt: project and reporter are the current values, so 648 bugs that later moved project and 1,207 whose reporter later changed may not match what was filed.
- **Priority** is the value 14 days after filing (5.4% changed in that time). **Resolution time** is hours to first resolution, capped at 90 days (for 23 bugs with no resolution in the changelog, the current resolution date is used); a bug still open at the cap is labelled 90 days, never zero. Every outcome is kept: fixed, won't-fix, duplicate and never resolved (16.8%).
- **Each year from 2019 to 2025 is predicted by models trained on bugs whose outcomes had settled before that year began.** A bug filed in late November only counts as settled for resolution time in late February, even if it closed the next day, so it misses the next January's models.
- **Text scores inside the stacked model are also forward-only.** Training rows are cut into five chronological blocks, and each block is scored by a text model fit only on outcomes settled before it. The first block trains the text model but is left out of the final model.
- **2019 picks the model family** (Random Forest for priority, XGBoost for resolution time); 2020–2025 test it unchanged. In 2019 itself, the text-only baseline had a higher priority macro-F1 than the chosen Random Forest (0.3215 against 0.3098).

For the last year's models, on 300 sampled 2025 bugs, the input with the largest mean absolute SHAP value is the project for both tasks and the second is a text score; grouped SHAP values sum to the model output to within 1e-5. The pandas feature code is the same as for the synthetic tickets. The Spark/pandas parity test checks that code on synthetic tickets only.

### Correction and earlier result

**Correction:** components removed within 15 minutes of filing were counted as present; fixing that changed the category on 137 of 96,086 bugs and moved average priority macro-F1 from 0.332 to 0.333 and resolution MAE by 0.2 hours, with no change to the conclusions.

**Earlier result, kept for the record.** A first version tested on 50,855 fixed bugs with a single 70/15/15 split by filing date and reported priority macro-F1 0.360 and resolution MAE 1,005 hours ([metrics](artifacts/jira/metrics.json)). It is not comparable to the table above. It used only fixed bugs, labelled current priorities and last resolution dates, used later field values as inputs, counted training outcomes that weren't known at the test cutoff, and shuffled the inner stacking folds. Its population, targets and test period also differ.

## Demo on generated data

[![Home page of the demo](docs/home.jpg)](https://richithareddyy-ticket-triage.streamlit.app)

Pick a sample ticket or write your own, then press **Triage**. The ticket is stamped with a priority, an expected resolution time, and its SLA status:

![A triaged ticket](docs/triage.jpg)

The paper trail lists the main factors behind each prediction as SHAP contributions, plus the words that drove the text scores:

![The paper trail with SHAP factors](docs/paper-trail.jpg)

The **Model evaluation** tab shows the synthetic metrics and the Jira results.

The hosted app may take up to a minute to wake if nobody has opened it recently.

The first version, which predates this repository's history, represented text with 3,000 TF-IDF features. Its SHAP explanations often pointed to missing words: “the word *would* isn’t in this ticket.” That wasn’t useful. Now a small text model turns the message into a few scores, which XGBoost combines with the other ticket details. During training, each score comes from a model that did not train on that ticket. So a ticket's own label never trains the model that scores its text.

### Synthetic results

Training and evaluation use **20,000 synthetic tickets**, split into 14,000 training, 3,000 validation, and 3,000 test examples. The final XGBoost models report:

| Task | Test result | Baseline |
| --- | --- | --- |
| Priority | Macro-F1 0.705 | Majority class: 0.130 |
| Resolution time | MAE 12.2 hours | Median: 24.4 hours |

These results describe the generated dataset, not performance on a real support queue. [Committed metrics](artifacts/metrics.json) contain the candidate comparisons and final results. SHAP shows how inputs influenced the model’s prediction; it does not show what caused a ticket to take longer.

The results above are the easy case: the models are learning rules that were written into the data generator.

## Results

The committed [`artifacts/metrics.json`](artifacts/metrics.json) records 14,000 training, 3,000 validation, and 3,000 test tickets. [`triage/train.py`](triage/train.py) selects each model on validation, refits the winner on training plus validation, then reports the final test results below:

| Task | Model | Metric | Baseline |
|---|---|---|---|
| Priority | **XGBoost** | **macro-F1 0.705**, accuracy 0.688 | majority class: macro-F1 0.130 |
| Resolution time | **XGBoost** | **MAE 12.2 h**, median AE 4.6 h, R² (log) 0.82 | median: MAE 24.4 h |

Candidate-model test scores before that refit (all candidates use the same training split). This is why the XGBoost macro-F1 here is 0.701 rather than the final model’s 0.705:

| Priority | macro-F1 | | Resolution time | MAE (h) |
|---|---|---|---|---|
| Logistic Regression | 0.684 | | Ridge | 12.94 |
| Random Forest | 0.697 | | Random Forest | 12.40 |
| **XGBoost** | **0.701** | | **XGBoost** | **12.19** |

- Almost all priority errors fall between **adjacent** levels (Medium↔High, Low↔Medium). Across 3,000
  test tickets, no Low ticket was predicted Critical and no Critical ticket was predicted Low.
- XGBoost's edge over the linear models comes from **interactions**. For example, off-hours tickets wait
  longer, except for enterprise customers who have 24/7 support, and "urgent" means less coming from
  free-tier customers.
- The generator adds label noise. The observed F1 is a result on this synthetic distribution, not a measured ceiling for real support queues.
- The API returns request timing as `latency_ms`; there is no committed latency benchmark report.

<p float="left">
  <img src="artifacts/shap_priority.png" width="49%" />
  <img src="artifacts/shap_resolution.png" width="49%" />
</p>

---

## Architecture

```
                         ┌──────────── batch (training) ────────────┐
 tickets.csv ──► PySpark feature job ──► features.parquet ──► train.py ──► model.joblib
                 (Spark SQL + pandas UDFs     │                  │  LR / RF / XGBoost
                  running NLTK)               │                  │  select on validation
                                              │                  └► metrics.json, SHAP plots
                         └────────────────────┴─────────────────────┘

                         ┌──────────── online (serving) ────────────┐
 Streamlit UI ──HTTP──► Flask API (gunicorn) ──► pandas features ──► model + SHAP
   :8501                   :5000                 (same logic as Spark,
                                                  verified by a parity test)
                         └───── Docker (ECS Fargate templates) ──────┘
```

### Features

| Group | Features |
|---|---|
| Text (NLTK) | lowercase → regex tokenize → stopword removal (keeping negations/urgency words such as *not*, *down*, *all*) → WordNet lemmatization; error codes collapsed to a token |
| Text statistics | length, word count, `!`/`?` counts, uppercase ratio, urgency-keyword count, has-error-code, VADER sentiment |
| Metadata | channel, product, customer tier, customer-selected category (noisy), attachments, tickets in last 30 days |
| Time | hour, day of week, weekend, business hours |

### Model: stacked text + gradient boosting

```
clean_text ─ TF-IDF (1–2 grams) ─ linear text model ─ out-of-fold scores ─┐
categorical ─ one-hot ────────────────────────────────────────────────────┼─► XGBoost / RF / LR
numeric ─ scaled ─────────────────────────────────────────────────────────┘
```

The first version fed 3,000 raw TF-IDF columns straight into XGBoost. Accuracy was similar, but SHAP
explanations were dominated by words being *absent* ("the word *would* isn't in this ticket"), which
tells an agent nothing. A linear text model now compresses the text into a few dense scores
(P(priority | text), or expected log-hours), and the tree model learns how those scores interact
with the metadata. The text scores are produced **out of fold** during training so the final model never
sees text predictions fit on its own labels.

The interface exposes two different kinds of explanation:
- **SHAP on the final model**, e.g. "text signal P(Critical)=0.94: +1.85, customer_tier=enterprise: +0.88"
- **Linear term contributions** to the text model’s raw score, e.g. `urgent` +1.48, `nothing load` +0.55

One-hot columns are summed back into their source field, e.g. a single `customer_tier` contribution,
and a test confirms the grouped contributions plus the base value add up to the model output.

### Resolution time
Trained on `log1p(hours)` because the target is heavily right-skewed (median 14 h, max 500 h).
Errors are reported back in hours. Each prediction is compared to a per-priority SLA target
(Critical 4 h, High 24 h, Medium 72 h, Low 168 h) to flag breach risk.

---

## Data

Real support-ticket datasets with resolution times are proprietary, so [`triage/data.py`](triage/data.py)
generates a synthetic corpus (20,000 tickets by default) with explicit rules connecting issue type, customer metadata, priority, and resolution time. Those rules make model behavior easier to inspect; SHAP explains the fitted model and does not establish causal effects:

- 10 issue types (outage, security, data loss, bug, performance, login, billing, integration, how-to,
  feature request), each with its own severity and base resolution time
- Customer-written text with urgency phrases, blast radius ("all of our users are affected"),
  frustration, error codes and politeness
- Priority is driven by issue severity, tier, urgency, blast radius, repeat contacts and noise.
  Resolution time is driven by issue type, priority, tier, channel, weekend/after-hours and noise.
- Realistic messiness: 15% of customer-selected categories are wrong, free-tier "urgent" is discounted,
  enterprise gets 24/7 coverage, and feature requests ignore priority (they go to the backlog)

To use real data, provide a CSV with the columns in `triage/features.py::RAW_COLUMNS` plus
`priority` and `resolution_hours`.

---

The engineering question is how to turn ticket text into predictions that can be served and inspected. The out-of-fold text stage scores each training ticket with a model that did not train on it, while grouped SHAP values make metadata contributions easier to read.

## Quick start

Requires Python 3.9–3.12 and Docker. On macOS, XGBoost also needs `brew install libomp`.

```bash
make setup          # venv + dependencies
make data           # generate 20k tickets -> data/tickets.csv
make train          # features, train + compare models -> artifacts/
make up             # Dockerized API (:5050) + UI (:8501)
```

Open http://localhost:8501.

### Local run notes

Requires Python 3.9–3.12 (the pinned NumPy has no prebuilt wheels for 3.13 or later) and Docker. `make setup` uses whatever `python3` is on your PATH. On macOS, XGBoost also needs `libomp`.

Open http://localhost:8501; the Flask API runs on port 5050 (`API_PORT` changes it). The trained model is committed, so `make up` alone is enough; `make data` writes `data/tickets.csv`, and `make train` overwrites the files in `artifacts/`.


Other targets:

```bash
make spark          # PySpark feature job (runs in Docker; bundles Java 17)
make train-spark    # train from the Spark-built feature table
make test           # pytest (+ Spark/pandas parity test in Docker)
make api / make ui  # run locally without Docker
```

## API

`POST /predict` with a single ticket or `{"tickets": [...]}` (up to 100). Add `?explain=true` for SHAP.

```bash
curl -s -X POST "localhost:5050/predict?explain=true" -H "Content-Type: application/json" -d '{
  "subject": "Production dashboard is down",
  "description": "Nothing loads, HTTP 503 on every request. All of our users are affected. Urgent!",
  "channel": "phone", "product": "Dashboard", "customer_tier": "enterprise",
  "category": "outage", "created_at": "2026-09-27T02:15:00",
  "prior_tickets_30d": 2, "attachments": 1
}'
```

```json
{
  "priority": "Critical",
  "confidence": 0.9776,
  "priority_probabilities": {"Low": 0.0005, "Medium": 0.0027, "High": 0.0192, "Critical": 0.9776},
  "resolution_hours": 0.76,
  "sla_target_hours": 4,
  "sla_breach_risk": false,
  "explanation": {
    "priority": [
      {"feature": "text signal: P(Critical)", "value": 0.943, "shap": 1.8525},
      {"feature": "customer_tier = enterprise", "value": "", "shap": 0.8801},
      "..."
    ],
    "priority_key_terms": [{"term": "urgent", "weight": 1.4794}, {"term": "nothing load", "weight": 0.5547}, "..."],
    "resolution_time": ["..."],
    "resolution_key_terms": ["..."]
  },
  "latency_ms": 16.3
}
```

| Endpoint | Description |
|---|---|
| `GET /health` | liveness, loaded model names, test metrics |
| `GET /model` | model comparison, confusion matrix, global SHAP importance |
| `POST /predict` | predictions (`?explain=true` for SHAP) |

Required fields: `subject`, `description`, `channel` (email/web/chat/phone), `product`,
`customer_tier` (free/pro/enterprise). Optional: `category`, `created_at` (defaults to now),
`prior_tickets_30d`, `attachments`, `ticket_id`. Invalid input returns `400` with per-field messages.

## API and checks

`POST /predict` accepts a ticket or a batch of up to 100. Add `?explain=true` to request SHAP contributions. Predictions include a resolution-time estimate and a comparison with a fixed SLA target for the predicted priority (Critical 4 h, High 24 h, Medium 72 h, Low 168 h). `GET /health` returns the loaded models and `GET /model` the evaluation results. The API has no authentication. Environment variables: `MODEL_PATH` and `METRICS_PATH` (files the API loads), `PORT` (`make api` only), `API_URL` (where the UI finds the API; unset runs it in-process) and `NLTK_DATA` (NLTK files, downloaded on first use if missing).

Run `make test` for pytest and the Docker-based Spark/pandas parity check. `make spark` builds batch features; `make train-spark` rebuilds them and trains from that output. CI runs ruff, and runs pytest (including the parity check) on Python 3.9 and 3.12. API timing is per-request instrumentation, not a committed latency benchmark.

## Free public demo

[`demo/streamlit_app.py`](demo/streamlit_app.py) runs the Streamlit UI with the Flask app loaded
in-process (through its test client), so validation and responses match the HTTP API exactly and only
one process is needed. [`demo/Dockerfile`](demo/Dockerfile) packages it into a lean image that fits a
512 MB free instance (measured: ~370 MB resident, no out-of-memory kills under a hard 512 MB limit).

```bash
make demo             # run it locally at http://localhost:8501
```

The live demo runs on **Streamlit Community Cloud** (main file `demo/streamlit_app.py`, Python 3.11,
dependencies from [`demo/requirements.txt`](demo/requirements.txt)).

Alternatively, to host it free on [Render](https://render.com):

1. Push this repo to GitHub (public).
2. Sign in to Render with GitHub, choose **New → Blueprint**, and select this repository.
   Render reads [`render.yaml`](render.yaml) and builds `demo/Dockerfile` on the free plan.

Free instances sleep after about 15 minutes without traffic, so the first visit after a break takes
up to a minute to wake up.

For hosts that run a single Docker service with more memory, `make space` builds an image with the
separate API and UI processes together.

## Deploying to AWS

[`deploy/aws/deploy.sh`](deploy/aws/deploy.sh) builds both images for `linux/amd64`, pushes them to
**ECR**, and deploys [`cloudformation.yaml`](deploy/aws/cloudformation.yaml):

- **ECS Fargate** cluster with two services: API (1 vCPU / 2 GB) and UI (0.5 vCPU / 1 GB)
- **Application Load Balancer**: UI on port 80, API on port 8080, with health checks on `/health` and `/_stcore/health`
- Tasks only accept traffic from the load balancer; logs go to **CloudWatch** (`/ecs/ticket-triage`)
- Deployment circuit breaker with automatic rollback

```bash
aws configure                                   # credentials for your account
AWS_REGION=us-east-1 ALLOWED_CIDR="$(curl -s ifconfig.me)/32" make deploy
AWS_REGION=us-east-1 make teardown             # delete everything when done
```

It uses the default VPC unless `VPC_ID` / `SUBNET_IDS` are set. Running cost is roughly the ALB plus
1.5 vCPU of Fargate; tear it down when you're not using it.

At larger data volumes, the Spark feature job ([`triage/spark_features.py`](triage/spark_features.py))
runs unchanged on EMR or EMR Serverless via `spark-submit`, reading from and writing to S3.

## Tests

```bash
make test
```

- **Features**: counts, time features, lemmatization, negation handling, missing-value handling
- **Model**: trains end-to-end through the real CLI, beats baselines, orders obvious cases correctly,
  and **grouped SHAP values add up exactly to the model output**
- **API**: single/batch requests, explanations, ID passthrough, optional-field defaults, 400/404/405 cases
- **Spark parity**: the PySpark and pandas pipelines produce identical features (runs in Docker). This
  test caught a real bug: Spark's `round()` rounds half-up while NumPy rounds half-to-even.

## Limits of the predictions

The train, validation, and test rows come from the same generator and use a random stratified split. They do not test temporal drift or transfer to real customer language. The SLA flag compares a point estimate with a fixed threshold; it is not a calibrated probability of missing an SLA. SHAP values are in the final model's output space, and the displayed top terms are only part of the linear text model's score.

## Project layout

```
triage/
  data.py             synthetic ticket generator
  text.py             NLTK: cleaning, lemmatization, VADER sentiment
  features.py         feature engineering (pandas, used for training + serving)
  spark_features.py   same features in PySpark for batch processing
  model.py            stacked pipelines, LR/RF/XGBoost, SHAP explainer
  train.py            train, compare, select, evaluate; writes artifacts
  predict.py          inference + explanations + SLA flag
  jira.py             downloads Apache Jira bugs and rebuilds their inputs as filed
  temporal.py         rolling forward-in-time evaluation on those bugs
api/                  Flask app + gunicorn entry point
ui/                   Streamlit app
tests/                pytest suite
deploy/aws/           CloudFormation template, deploy + teardown scripts
demo/                 single-process demo (entry point, Dockerfile, requirements) for free hosting
render.yaml           Render blueprint for the free demo
Dockerfile            API, UI and single-container demo images (multi-target)
Dockerfile.spark      Spark job image (Java 17)
```
