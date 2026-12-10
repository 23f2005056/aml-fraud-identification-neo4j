from pathlib import Path
import json
import gc

import duckdb
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from xgboost import XGBClassifier


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

GRAPH_PATH = ROOT / "data/processed/graph_sample.parquet"
FEATURES_PATH = ROOT / "data/processed/ml_features.parquet"

MODEL_PATH = ROOT / "models/aml_hybrid_xgb.json"
PREPROCESSOR_PATH = ROOT / "models/aml_hybrid_preprocessor.joblib"

MODEL_REPORT = ROOT / "reports/model_comparison.json"

OUTPUT_PATH = ROOT / "data/processed/dashboard_alerts.parquet"
OUTPUT_TMP = ROOT / "data/processed/dashboard_alerts.tmp.parquet"

REPORT_PATH = ROOT / "reports/dashboard_data_summary.json"

TEMP_DIR = Path.home() / "aml_sentinel_duckdb_temp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

for path in [
    GRAPH_PATH,
    FEATURES_PATH,
    MODEL_PATH,
    PREPROCESSOR_PATH,
    MODEL_REPORT,
]:
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")


# ============================================================
# 2. EXACT MODEL FEATURE ORDER
#
# These must match scripts/train_aml_models.py.
# Do not rearrange the columns.
# ============================================================

NUMERIC_BASE = [
    "log_amount_paid",
    "log_amount_received",
    "amount_paid_received_ratio",
    "same_currency_flag",
    "cross_bank_flag",
    "is_self_transfer_flag",
    "transaction_hour",
    "transaction_day_of_week",
    "is_weekend_flag",
]

GRAPH_FEATURES = [
    "sender_outgoing_count_24h",
    "sender_incoming_count_24h",
    "sender_outgoing_count_60m",
    "sender_incoming_count_60m",
    "sender_incoming_external_count_60m",
    "sender_unique_receivers_prior",
    "sender_unique_senders_prior",
    "receiver_incoming_count_24h",
    "receiver_outgoing_count_24h",
    "receiver_incoming_count_60m",
    "receiver_outgoing_count_60m",
    "receiver_incoming_external_count_60m",
    "receiver_unique_senders_prior",
    "receiver_unique_receivers_prior",
    "new_counterparty_flag",
    "sender_recent_inflow_flag",
]

CATEGORICAL = [
    "payment_currency",
    "receiving_currency",
    "payment_format",
]

HYBRID_FEATURES = NUMERIC_BASE + GRAPH_FEATURES + CATEGORICAL

EXPECTED_FEATURE_COUNT = 28


# ============================================================
# 3. LOAD REFERENCE THRESHOLD
# ============================================================

with open(MODEL_REPORT, "r", encoding="utf-8") as file:
    model_report = json.load(file)

threshold = float(
    model_report["models"]["tabular_plus_graph"][
        "selected_validation_threshold"
    ]
)

print("=" * 65)
print("AML SENTINEL — DASHBOARD DATA PREPARATION")
print("=" * 65)

print("Model:", MODEL_PATH.name)
print("Reference validation threshold:", threshold)


# ============================================================
# 4. VERIFY GRAPH SCORING TRANSACTIONS
# ============================================================

print("\n[1/6] Connecting to DuckDB...")

con = duckdb.connect()

con.execute("SET memory_limit = '512MB'")
con.execute("SET threads = 1")
con.execute("SET preserve_insertion_order = false")
con.execute("SET max_temp_directory_size = '50GB'")
con.execute(
    f"SET temp_directory = '{TEMP_DIR.as_posix()}'"
)

graph_path_sql = str(GRAPH_PATH).replace("'", "''")
features_path_sql = str(FEATURES_PATH).replace("'", "''")

try:
    graph_summary = con.execute(f"""
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT transaction_id) AS unique_ids

        FROM read_parquet('{graph_path_sql}')

        WHERE data_role = 'scoring'
    """).fetchone()

    graph_count = int(graph_summary[0])
    graph_unique = int(graph_summary[1])

    print("Graph scoring rows:", f"{graph_count:,}")
    print("Unique graph transaction IDs:", f"{graph_unique:,}")

    if graph_count != graph_unique:
        raise RuntimeError(
            "Duplicate transaction IDs found in graph scoring data."
        )


    # ========================================================
    # 5. JOIN USING EXACT TRANSACTION IDS
    # ========================================================

    print("\n[2/6] Matching graph transactions to ML features...")

    feature_df = con.execute(f"""
        SELECT
            f.*,
            g.data_role

        FROM read_parquet('{features_path_sql}') f

        INNER JOIN (

            SELECT
                transaction_id,
                data_role

            FROM read_parquet('{graph_path_sql}')

            WHERE data_role = 'scoring'

        ) g

        ON f.transaction_id = g.transaction_id

        ORDER BY f.timestamp, f.transaction_id
    """).df()

finally:
    con.close()


matched_count = len(feature_df)

print("Matched transactions:", f"{matched_count:,}")

if matched_count != graph_count:
    raise RuntimeError(
        f"Expected {graph_count} matched rows, got {matched_count}."
    )

if feature_df["transaction_id"].duplicated().any():
    raise RuntimeError("Duplicate transaction IDs after joining.")

splits = feature_df["data_split"].value_counts().to_dict()

print("Chronological split distribution:", splits)

if set(feature_df["data_split"].unique()) != {"train"}:
    raise RuntimeError(
        "Unexpected data splits in the graph-backed scoring sample."
    )

if not (feature_df["data_role"] == "scoring").all():
    raise RuntimeError("Unexpected graph data roles found.")


# ============================================================
# 6. VERIFY MODEL INPUT COLUMNS
# ============================================================

print("\n[3/6] Verifying model features...")

missing_features = [
    name
    for name in HYBRID_FEATURES
    if name not in feature_df.columns
]

if missing_features:
    raise RuntimeError(
        f"Missing model features: {missing_features}"
    )

if len(HYBRID_FEATURES) != EXPECTED_FEATURE_COUNT:
    raise RuntimeError(
        "Expected exactly 28 model features."
    )

print("Model feature count:", len(HYBRID_FEATURES))
print("All model features available.")

# Load model and preprocessor.
print("\n[4/6] Loading saved hybrid model...")

model = XGBClassifier()
model.load_model(str(MODEL_PATH))

preprocessor = joblib.load(PREPROCESSOR_PATH)

# Check the training-time input column order where available.
if hasattr(preprocessor, "feature_names_in_"):

    saved_feature_order = list(preprocessor.feature_names_in_)

    if saved_feature_order != HYBRID_FEATURES:
        raise RuntimeError(
            "Dashboard feature order differs from training-time "
            "preprocessor feature order."
        )

print("Model and preprocessor loaded.")
print("No model retraining will be performed.")


# ============================================================
# 7. TRANSFORM USING SPARSE INPUT
# ============================================================

print("\n[5/6] Transforming dashboard transactions...")

X = preprocessor.transform(
    feature_df[HYBRID_FEATURES]
)

if sparse.issparse(X):
    X = X.tocsr().astype(np.float32)
else:
    # Do not silently convert unexpected dense output.
    raise RuntimeError(
        "Expected sparse CSR model input, but the preprocessor "
        "returned a dense matrix."
    )

print("Input matrix:", type(X).__name__)
print("Matrix shape:", X.shape)

if X.shape[1] != EXPECTED_FEATURE_COUNT + 18:
    # One-hot columns are added for categorical fields.
    # This is a diagnostic check, not a fixed expectation.
    print(
        "Note: transformed feature count differs from the "
        "simple numeric-plus-categorical column count."
    )


# ============================================================
# 8. MODEL INFERENCE
# ============================================================

print("\nScoring graph-backed transactions...")

probabilities = model.predict_proba(X)[:, 1]

if len(probabilities) != matched_count:
    raise RuntimeError("Prediction count does not match transaction count.")

if not np.isfinite(probabilities).all():
    raise RuntimeError("Non-finite model scores detected.")

if np.any(probabilities < 0) or np.any(probabilities > 1):
    raise RuntimeError("Model scores outside [0, 1].")

del X
gc.collect()

print("Predictions generated:", f"{len(probabilities):,}")


# ============================================================
# 9. BUILD DASHBOARD DATA
# ============================================================

print("\n[6/6] Preparing dashboard alert dataset...")

results = pd.DataFrame({
    "transaction_id": feature_df["transaction_id"],
    "timestamp": feature_df["timestamp"],

    "from_bank": feature_df["from_bank"],
    "to_bank": feature_df["to_bank"],

    "from_account_id": feature_df["from_account_id"],
    "to_account_id": feature_df["to_account_id"],

    # Names expected by the Streamlit application.
    "sender_account": feature_df["from_account_id"],
    "receiver_account": feature_df["to_account_id"],

    "amount_paid": feature_df["amount_paid"],
    "payment_currency": feature_df["payment_currency"],

    "amount_received": feature_df["amount_received"],
    "receiving_currency": feature_df["receiving_currency"],

    "payment_format": feature_df["payment_format"],

    "is_self_transfer_flag": feature_df["is_self_transfer_flag"],
    "cross_bank_flag": feature_df["cross_bank_flag"],

    # Model output.
    "model_risk_score": probabilities,

    # Reference threshold from validation.
    "reference_threshold": threshold,

    # Presentation categories only; not regulatory categories.
    "risk_level": np.where(
        probabilities >= threshold,
        "High",
        np.where(
            probabilities >= threshold * 0.5,
            "Medium",
            "Low"
        )
    ),

    "data_split": feature_df["data_split"],
    "data_role": feature_df["data_role"],

    # Evaluation-only target.
    "is_laundering": feature_df["is_laundering"].astype("int8"),
})

# Add the graph sample scope to every record.
results["graph_period"] = "2022-09-07 16:00 to 17:00"

results["evaluation_warning"] = (
    "Training-period demonstration scores; not out-of-sample performance."
)

# Sort highest-risk alerts first.
results = results.sort_values(
    "model_risk_score",
    ascending=False
).reset_index(drop=True)


# ============================================================
# 10. SAVE AND VALIDATE
# ============================================================

if OUTPUT_TMP.exists():
    OUTPUT_TMP.unlink()

results.to_parquet(
    OUTPUT_TMP,
    index=False,
    compression="zstd"
)

# Verify the temporary output before replacing final output.
check = pd.read_parquet(OUTPUT_TMP)

if len(check) != graph_count:
    raise RuntimeError("Saved dashboard row count does not match.")

if check["transaction_id"].duplicated().any():
    raise RuntimeError("Duplicate IDs in saved dashboard dataset.")

if not np.isfinite(check["model_risk_score"]).all():
    raise RuntimeError("Invalid model scores in saved dataset.")

if not (check["data_split"] == "train").all():
    raise RuntimeError("Unexpected data split in dashboard dataset.")

OUTPUT_TMP.replace(OUTPUT_PATH)


# ============================================================
# 11. SAVE DASHBOARD DATA REPORT
# ============================================================

positive_count = int(check["is_laundering"].sum())

report = {
    "dashboard_dataset": str(OUTPUT_PATH),
    "transactions": int(len(check)),
    "unique_transaction_ids": int(
        check["transaction_id"].nunique()
    ),
    "positive_synthetic_labels": positive_count,
    "negative_synthetic_labels": int(
        len(check) - positive_count
    ),
    "data_split": "train",
    "graph_data_role": "scoring",
    "graph_period": "2022-09-07 16:00 to 17:00",
    "matching": {
        "graph_scoring_rows": graph_count,
        "matched_feature_rows": matched_count,
        "missing_rows": graph_count - matched_count,
    },
    "model": "aml_hybrid_xgb.json",
    "preprocessor": "aml_hybrid_preprocessor.joblib",
    "model_feature_count": len(HYBRID_FEATURES),
    "input_matrix_format": "scipy CSR sparse",
    "reference_threshold": threshold,
    "risk_level_definition": {
        "high": f"score >= {threshold}",
        "medium": (
            f"score >= {threshold * 0.5:.6f} "
            f"and score < {threshold}"
        ),
        "low": f"score < {threshold * 0.5:.6f}",
    },
    "warnings": [
        "Graph-backed transactions belong to the training period.",
        "Positive training examples were retained in model training.",
        "Some negative training transactions may also have been sampled.",
        "These scores are for dashboard workflow demonstration, "
        "not independent performance evaluation.",
        "Synthetic ground-truth labels are for evaluation only.",
        "Model scores are not calibrated real-world probabilities.",
    ],
}

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=2)

print("\n===== DASHBOARD DATA SUMMARY =====")
print("Transactions:", f"{len(check):,}")
print("Unique transaction IDs:", check["transaction_id"].nunique())
print("Positive synthetic labels:", positive_count)
print("Negative synthetic labels:", len(check) - positive_count)

print("\nRisk-level distribution:")
print(check["risk_level"].value_counts().to_string())

print("\nModel score summary:")
print(check["model_risk_score"].describe().to_string())

print("\nDashboard data saved:")
print(OUTPUT_PATH)

print("\nReport saved:")
print(REPORT_PATH)

print("\nDASHBOARD DATA PREPARATION COMPLETED SUCCESSFULLY.")

