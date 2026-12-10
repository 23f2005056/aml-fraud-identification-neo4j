# AML Sentinel — Starter Repository

Graph-enhanced AML alert triage prototype using IBM AML-Data, Neo4j, XGBoost, SHAP, LangGraph and Streamlit.

> This is a synthetic-data research prototype. A high score means “prioritise for review”; it does not establish that an account or person committed a crime.

## 1. Environment

These commands assume Ubuntu in WSL2 with Docker Desktop integration enabled.

```bash
python3 --version
# Python 3.11 or 3.12 is recommended for a smoother dependency experience.

mkdir -p ~/projects
cd ~/projects
unzip ~/Downloads/aml-sentinel-starter.zip
cd aml-sentinel-starter

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-core.txt
```

If `python3-venv` is missing on Ubuntu:

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip unzip
```

## 2. Download IBM AML-Data

Use either the official IBM data page or the Kaggle mirror documented by IBM:

- https://github.com/IBM/AML-Data
- https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml

For Kaggle CLI:

1. Create an API token in your Kaggle account settings.
2. Put `kaggle.json` in `~/.kaggle/` and run `chmod 600 ~/.kaggle/kaggle.json`.
3. Install and download:

```bash
pip install kaggle
mkdir -p data/raw
kaggle datasets download \
  -d ealtman2019/ibm-transactions-for-anti-money-laundering-aml \
  -p data/raw --unzip
```

Find the HI-Small transaction CSV (often `HI-Small_Trans.csv`) and keep the original file unchanged under `data/raw/`.

**Licence note:** IBM's repository code and the dataset have different licences. Follow the data licence stated by IBM for AML-Data; do not assume the CSV itself is Apache-2.0 merely because the repository is.

## 3. Profile the file before cleaning

Do not assume exact row counts, duplicate-column suffixes, or class prevalence. Run:

```bash
python scripts/profile_dataset.py data/raw/HI-Small_Trans.csv
```

The script reports the raw header, DuckDB-parsed schema, row count, laundering-label distribution and a small sample. It writes `reports/data_profile.json`.

If your downloaded file has a different name:

```bash
find data/raw -type f
python scripts/profile_dataset.py "data/raw/YOUR_FILENAME.csv"
```

## 4. Start Neo4j after dataset profiling

Copy the example environment file:

```bash
cp .env.example .env
```

Edit `.env` and set a strong local password. Then start Neo4j:

```bash
docker compose up -d
```

Open:

- Browser: http://localhost:7474
- Bolt: `bolt://localhost:7687`
- Username: `neo4j`

Check the container:

```bash
docker compose ps
docker compose logs --tail=50 neo4j
```

Do not commit `.env` or real credentials.

## 5. Install project dependencies in stages

Install these only when the corresponding milestone begins:

```bash
# ML and explainability
pip install -r requirements-ml.txt

# Neo4j Python driver
pip install -r requirements-graph.txt

# Streamlit UI and graph visualisation
pip install -r requirements-app.txt

# Agent workflow and LLM integration
pip install -r requirements-agent.txt
```

## 6. Project design rules

1. Keep account identifiers as strings; do not convert them to integers.
2. Account identity is `bank_id + "::" + account_reference`.
3. Assign a stable transaction ID using source-file identity and source row number.
4. Model the graph as `(:Account)-[:SENT]->(:Transaction)-[:RECEIVED_BY]->(:Account)`.
5. Keep the laundering label out of Neo4j inference properties and all model features. Retain it separately for offline evaluation.
6. Generate graph and behavioural features point-in-time: a transaction at time `t` may only use transactions strictly earlier than `t`.
7. Use chronological train/validation/test splits. Compare tabular-only and graph-enhanced models on the exact same rows and split.
8. Report Average Precision / PR-AUC, Precision@K and Recall@K; do not rely on accuracy alone.
9. SHAP explains model contributions, not criminal intent or real-world causation.
10. The LLM may summarise a supplied evidence bundle but must not invent facts, change the risk score, or make a compliance decision.

## Current milestone

**Milestone 1:** Create the local environment, download the data, profile the exact file, and record the observed schema and label balance. Do not start model training until this profile is reviewed.
