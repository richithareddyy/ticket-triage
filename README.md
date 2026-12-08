# Support Ticket Triage

A ticket arrives. How urgent is it, and how long might it take to resolve? This project is a triage model that estimates both from the ticket text and details such as its channel and product, then shows which inputs influenced each prediction. It also includes a forward-in-time evaluation of the pipeline on real Apache Jira bug reports, which comes first below, including where the models lose to simple baselines. The demo uses synthetic tickets.

**[Live demo → richithareddyy-ticket-triage.streamlit.app](https://richithareddyy-ticket-triage.streamlit.app)** (synthetic tickets)

Python, scikit-learn, XGBoost, SHAP, NLTK, Flask, Streamlit, PySpark, Docker.

## Main result: Real-data check

To test the pipeline on real data, it runs on **96,086 bug reports** from the public Apache Jira tracker (Hive, Spark, Kafka, HBase, HDFS, YARN, Flink, Cassandra), of which 93,519 were still open 15 minutes after filing. Only those are used. The models train on earlier bugs and are tested on the 25,856 filed from 2020 to 2025; bugs filed in 2026 are not used.

Averages over the six test years, each weighted equally. Text only is a TF-IDF linear model; metadata only is the chosen model family without text:

| Metric | Model | Majority / median | Text only | Metadata only |
| --- | --- | --- | --- | --- |
| Priority macro-F1 | **0.333** | 0.214 | 0.296 | 0.297 |
| Priority accuracy | 71.5% | **74.6%** | 71.7% | 46.8% |
| Resolution MAE | 867 h | 916 h | **867 h** | 897 h |
| Resolution median error | 508 h | **374 h** | 520 h | 491 h |

Priority has a modest, real signal. The model beats every simple baseline on macro-F1 in five of six years (0.33–0.36 against at most 0.31), but not in 2025 (0.266 against 0.298), and its accuracy is below always answering Medium. Resolution time is not useful: on MAE the full model is no better than the text-only model (it beats every baseline in three of six years), and its median error is worse than predicting the median. Its median error is lower than the text-only model's (508 against 520 hours).

Full method, data caveats and the earlier result: [Real-data check in GUIDE](GUIDE.md#real-data-check-apache-jira).

## Demo

![A triaged ticket](docs/triage.jpg)

Walkthrough and synthetic results: [Demo on generated data in GUIDE](GUIDE.md#demo-on-generated-data).

## Run locally

```bash
make setup
make data
make train
make up
```

Requirements, ports and what each step writes: [Local run notes in GUIDE](GUIDE.md#local-run-notes).

## Main limits

- These are bug reports, not customer-support tickets.
- The hosted demo still uses the synthetic model.
- The API has no authentication.

Full list: [Limits of the predictions](GUIDE.md#limits-of-the-predictions) · [Real-data check](GUIDE.md#real-data-check-apache-jira) · [API and checks](GUIDE.md#api-and-checks)

[Full setup, API example, and deployment](GUIDE.md) · [Training code](triage/train.py) · [Feature definitions](triage/features.py) · [License (MIT)](LICENSE)
