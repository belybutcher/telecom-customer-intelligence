# Nile Connect — Telecom Customer Intelligence

An end-to-end customer intelligence application and interactive Streamlit dashboard for **Nile Connect**, combining predictive churn and billing models, customer segmentation, and bundle recommendations with local and containerized deployment support.

## Key Features & Dashboard Structure

The interactive dashboard (`app/streamlit_app.py`) is organized into four tabs:

* **Executive Overview:** High-level KPIs, customer base metrics, and executive summary insights.
* **Churn & Bill Simulator:** Interactive what-if simulator for predicting monthly bills and customer churn risk.
* **Behavioral Segments:** Exploration of customer behavioral segments and usage patterns.
* **Bundle Recommender:** Bundle and cross-sell recommendations powered by mined association rules.

## Project Structure

```text
telecom-customer-intelligence/
├── app/
│   └── streamlit_app.py        # Multi-tab Streamlit GUI application
├── data/
│   ├── customers.csv           # Customer dataset
│   └── usage_behavior.csv      # Customer usage behavior dataset
├── models/
│   ├── bill_regressor.joblib   # Serialized monthly bill regression model
│   ├── churn_classifier.joblib # Serialized churn classification model
│   ├── segment_bundle.joblib   # Serialized segmentation bundle
│   └── association_rules.parquet # Serialized association rules (stringified itemsets)
├── Dockerfile                  # Container image definition for Streamlit on port 8501
├── requirements.txt            # Python dependencies
└── README.md
```


## Local Setup & Running

## 1. Run with Python / Streamlit

``` Bash
$ git clone [https://github.com/belybutcher/telecom-customer-intelligence.git](https://github.com/belybutcher/telecom-customer-intelligence.git)
$ cd telecom-customer-intelligence
$ pip install --no-cache-dir -r requirements.txt
$ streamlit run app/streamlit_app.py
```

## 2. Build & Run with Docker
``` Shell
$docker build -t nile-connect-app .$ docker run -d --name nile-connect-app -p 8501:8501 nile-connect-app:latest
  ```

## 3. Pull & Run Pre-Built Image from Docker Hub
``` Shell
$docker pull belal9yaseen/nile-connect-app:latest$ docker run -d --name nile-connect-app --restart unless-stopped -p 8501:8501 belal9yaseen/nile-connect-app:latest
```
