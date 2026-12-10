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
