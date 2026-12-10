# AML Sentinel
### Graph-Enhanced Anti-Money Laundering Transaction Monitoring

AML Sentinel is a research prototype for prioritising potentially suspicious financial transactions using machine learning and transaction-network analysis.

It combines:
- **XGBoost** for transaction risk scoring.
- **Neo4j** for modelling relationships between accounts and transactions.
- **Graph-based behavioural features** to capture account activity and counterparty relationships.
- **SHAP** for explaining model predictions.
- **Streamlit** for an interactive investigation dashboard.

> **Important:** This project uses synthetic AML data. A high risk score indicates that a transaction may deserve further investigation. It does not establish that money laundering or any other crime has occurred.

---

## 1. Problem Statement

Traditional transaction monitoring systems often rely on predefined rules, such as transaction amount thresholds or unusually frequent transfers.

These rules can miss suspicious patterns involving relationships between accounts.

For example:
- An account suddenly transfers money to many previously unseen accounts.
- An account receives money from several different accounts within a short period.
- A transaction occurs as part of an unusual pattern of incoming and outgoing transfers.

AML Sentinel explores whether combining transaction-level information with graph-derived behavioural features can improve the prioritisation of suspicious transactions.

---

## 2. System Architecture

```mermaid
flowchart TD
    A[IBM Synthetic AML Dataset] --> B[Data Profiling and EDA]
    B --> C[Chronological Dataset Preparation]
    C --> D[Point-in-Time Feature Engineering]
    C --> E[Neo4j Transaction Graph]
    E --> F[Graph Behavioural Features]
    D --> G[Tabular Model]
    F --> H[Hybrid Model]
    D --> H
    G --> I[Model Evaluation]
    H --> I
    H --> J[SHAP Explainability]
    H --> K[Streamlit Dashboard]
    E --> K
    J --> K
```

---

## 3. Dataset

The project uses the **IBM AML transaction dataset (HI-Small)**, a synthetic dataset designed for anti-money laundering research.

| Metric | Value |
|---|---:|
| Total transactions | 5,078,345 |
| Unique sender accounts | 496,999 |
| Unique receiver accounts | 420,640 |
| Labelled laundering transactions | 5,177 |
| Data period | 1–18 September 2022 |

### Data preparation

The main machine-learning experiment uses transactions from 1–10 September 2022.

A chronological split was used to preserve the time order of transactions:

| Dataset | Period | Transactions | Positive labels |
|---|---|---:|---:|
| Warm-up | Sep 1 | 1,114,921 | 322 |
| Training | Sep 2–7 | 2,616,751 | 2,705 |
| Validation | Sep 8 | 482,773 | 539 |
| Testing | Sep 9–10 | 862,792 | 956 |

The chronological split simulates a practical setting where a model is trained on past transactions and evaluated on later transactions.

## 4. Transaction Graph Architecture

**Neo4j Schema**:
```
(:Account)-[:SENT]->(:Transaction)-[:RECEIVED_BY]->(:Account)
```

**Node Properties**:
- `Account`: account_id (String), bank_id (String)
- `Transaction`: transaction_id (String), timestamp (DateTime), amount_paid (Float), amount_received (Float), payment_currency (String), receiving_currency (String), payment_format (String)

**Graph Statistics**:
- Accounts: 46,637
- Transactions: 59,446
- Relationships: 118,892 (59,446 SENT + 59,446 RECEIVED_BY)

**Graph Sample**:
- September 7, 14:00-17:00 period
- 19,808 scoring transactions
- Used for dashboard visualization only

## 5. Point-in-Time Graph Feature Engineering

**Feature Categories**:
1. **Sender Activity**:
   - Outgoing counts (60m/24h)
   - Historical unique receivers
2. **Receiver Activity**:
   - Incoming counts (60m/24h)
   - Historical unique senders
3. **Counterparty Patterns**:
   - New counterparty flags
   - Cross-bank indicators

**Leakage Prevention**:
- Features calculated strictly BEFORE transaction time
- Historical-only windows for scoring
- Time constraints enforced in Cypher queries

## 6. Machine Learning Methodology

**Model Architectures**:
- **Tabular XGBoost**: Transaction attributes only (12 raw features).
- **Hybrid XGBoost**: Transaction and graph features (28 raw features).

**Training Configuration**:

```python
XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    tree_method="hist",
    n_jobs=2,
    max_bin=128,
)
```

**Training Data Imbalance Handling**:
- All positive training examples were retained.
- Negative examples were sampled at a deterministic 50:1
  negative-to-positive ratio.
- Random seed: 42.
- Validation and test datasets were not downsampled.

**Validation and Threshold Selection**:
- Tabular model threshold: 0.507261.
- Hybrid model threshold: 0.806424.
- Each threshold was selected by maximising F1 on the validation
  dataset and then applied to the test dataset.
- Evaluation used a chronological split rather than random
  cross-validation.

## 7. Model Performance

| Metric | Tabular XGB | Hybrid XGB |
|--------|-------------|------------|
| **PR-AUC** | 0.0778 | 0.3943 |
| **ROC-AUC** | 0.9226 | 0.9829 |
| **Precision** | 14.22% | 66.97% |
| **Recall** | 20.29% | 30.54% |
| **F1** | 0.1672 | 0.4195 |
| **Alerts Required** | 1,364 | 436 |

**Top-K Alert Efficiency**:
| Quantile | Precision | Recall |
|----------|-----------|--------|
| **Top 0.1%** | 43.80% | 39.54% |
| **Top 0.5%** | 13.98% | 63.08% |
| **Top 1.0%** | 8.11% | 73.22% |

**Evaluation Caveats**:

The test set was not completely blind because aggregate test-label
feature diagnostics were examined before model training. Performance
should therefore be interpreted with this limitation in mind.

The dataset is synthetic, and its patterns may not represent real-world
money laundering behaviour. Model outputs are risk scores used for
ranking and prioritisation, not calibrated probabilities.

## 8. SHAP Explainability

**Top Features by Mean Absolute SHAP Value**:

| Feature | Mean Absolute SHAP |
|---|---:|
| payment_format_ACH | 1.86597 |
| new_counterparty | 1.272949 |
| sender_unique_receivers_prior | 0.378731 |
| sender_outgoing_count_60m | 0.329576 |
| sender_outgoing_count_24h | 0.291688 |
| receiver_unique_senders_prior | 0.266153 |
| sender_unique_senders_prior | 0.257565 |
| receiver_incoming_external_count_60m | 0.215462 |

SHAP values describe contributions to model predictions. They do not
establish causation or prove that a transaction involves money laundering.


## 9. Streamlit Dashboard

The Streamlit dashboard provides four main views:

- **Overview**: Summary of the transaction monitoring data and model outputs.
- **Alert Queue**: Review and prioritisation of flagged transactions.
- **Transaction Investigation**: Detailed investigation of an individual
  transaction and its associated information.
- **Account Network Analysis**: Graph-based investigation of relationships
  between accounts and transactions.

The dashboard demonstrates an AML investigation workflow using synthetic
transaction data and graph-enhanced model scores. It is a research prototype,
not a production AML compliance system.

## 10. Project Structure

```text
aml-sentinel/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
│   ├── shap/
│   └── model_comparison.json
├── scripts/
│   ├── prepare_ml_dataset.py
│   ├── prepare_graph_sample.py
│   ├── import_graph.py
│   ├── graph_features.py
│   ├── validate_graph_features.py
│   ├── prepare_ml_features.py
│   ├── train_aml_models.py
│   ├── explain_aml_model.py
│   ├── prepare_dashboard_data.py
│   ├── test_neo4j.py
│   └── EDA and profiling scripts
├── app.py
├── docker-compose.yml
├── .env.example
├── requirements-core.txt
├── requirements-graph.txt
├── requirements-ml.txt
├── requirements-app.txt
└── requirements-agent.txt
```

## 11. Technology Stack

**Dependency groups**:

- `requirements-core.txt`: Core data-processing dependencies.
- `requirements-graph.txt`: Neo4j connectivity.
- `requirements-ml.txt`: Machine-learning and explainability libraries.
- `requirements-app.txt`: Streamlit dashboard dependencies.
- `requirements-agent.txt`: LangGraph and agent-related dependencies reserved
  for future agent development.

The LangGraph agent workflow is not currently implemented.


## 12. Installation

1. Clone repository:
```bash
git clone https://github.com/23f2005056/aml-fraud-identification-neo4j.git
cd aml-fraud-identification-neo4j
```

2. Create environment:
```bash
python -m venv .aml-venv
source .aml-venv/bin/activate  # Windows: .\\\.aml-venv\\Scripts\\activate
pip install --upgrade pip
```

3. Install dependencies:
```bash
pip install -r requirements-core.txt
pip install -r requirements-graph.txt
pip install -r requirements-ml.txt
pip install -r requirements-app.txt
```

## 13. Neo4j Configuration

1. Create `.env`:
```bash
cp .env.example .env
# Edit with your credentials
```

2. Start database:
```bash
docker compose up -d neo4j
```

3. Verify connection:
```bash
python scripts/test_neo4j.py
# Should show 'SUCCESS: Connected to Neo4j!'
```

## 14. End-to-End Execution

First, configure `.env` and ensure Docker is running.

```bash
# 1. Start Neo4j
docker compose up -d neo4j

# 2. Prepare the chronological ML dataset
python scripts/prepare_ml_dataset.py

# 3. Prepare the September 7 graph sample
python scripts/prepare_graph_sample.py

# 4. Import graph data into Neo4j
python scripts/import_graph.py --limit 0 --batch-size 500

# 5. Generate point-in-time graph features
python scripts/graph_features.py

# 6. Validate graph features
python scripts/validate_graph_features.py

# 7. Prepare the final ML feature dataset
python scripts/prepare_ml_features.py

# 8. Train and evaluate the models
python scripts/train_aml_models.py

# 9. Generate SHAP explanations
python scripts/explain_aml_model.py

# 10. Prepare dashboard data
python scripts/prepare_dashboard_data.py

# 11. Launch the dashboard
streamlit run app.py
```

## 15. Limitations

1. **Dataset**: IBM synthetic transactions (not real banking data)
2. **Class Imbalance**: Training uses 50:1 negative sampling
3. **Calibration**: Scores are relative risk indicators, not probabilities
4. **Temporal Scope**: Graph limited to 3-hour sample (Sept 7, 16:00-17:00)
5. **Evaluation**: Test-set diagnostics examined during development

## 16. Future Work

1. **Agent Workflow**: LangGraph investigation pipeline
2. **Deployment**: API endpoints for real-time scoring
3. **Entity Resolution**: Longitudinal behavior tracking
4. **Calibration**: Probability scaling for operational use

## 17. Disclaimer

AML Sentinel is a RESEARCH PROTOTYPE:
- Not evaluated by financial regulators
- Uses SYNTHETIC transaction patterns
- Model outputs are RISK INDICATORS, not proof of criminal activity
- For academic purposes only - NOT FOR REAL-TIME MONITORING

"Synthetic patterns may not generalize to real-world money laundering schemes" - FinCEN Advis
