from pathlib import Path
import json

import duckdb
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import sparse

from xgboost import XGBClassifier


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/processed/ml_features.parquet"
MODEL_PATH = ROOT / "models/aml_hybrid_xgb.json"
PREPROCESSOR_PATH = ROOT / "models/aml_hybrid_preprocessor.joblib"

REPORTS = ROOT / "reports"
SHAP_DIR = REPORTS / "shap"

SHAP_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

if not DATA.exists():
    raise FileNotFoundError(DATA)

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

if not PREPROCESSOR_PATH.exists():
    raise FileNotFoundError(PREPROCESSOR_PATH)


# ============================================================
# 2. FEATURES
# Must match the hybrid training script.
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

CATEGORICAL = [
    "payment_currency",
    "receiving_currency",
    "payment_format",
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

FEATURES = NUMERIC_BASE + GRAPH_FEATURES + CATEGORICAL

TARGET = "is_laundering"


# ============================================================
# 3. LOAD A STRATIFIED VALIDATION SAMPLE
#
# All 539 positive validation transactions are selected.
# An equal number of negative validation transactions are
# selected deterministically.
#
# Labels are used only to select examples and compare SHAP
# contributions. They are NOT passed to the model.
# ============================================================

print("===== AML SENTINEL SHAP EXPLAINABILITY =====", flush=True)

con = duckdb.connect()
con.execute("SET memory_limit = '512MB'")
con.execute("SET threads = 1")

columns = (
    ["transaction_id", TARGET] + FEATURES
)

quoted_columns = ", ".join(
    f'"{column}"' for column in columns
)

data_path = str(DATA).replace("'", "''")

print("\n[1/6] Loading validation examples...", flush=True)

positive_df = con.execute(f"""
    SELECT {quoted_columns}

    FROM read_parquet('{data_path}')

    WHERE data_split = 'validation'
      AND is_laundering = 1

    ORDER BY transaction_id
""").df()

positive_count = len(positive_df)

if positive_count == 0:
    con.close()
    raise RuntimeError("No positive validation examples found.")

negative_df = con.execute(f"""
    SELECT {quoted_columns}

    FROM read_parquet('{data_path}')

    WHERE data_split = 'validation'
      AND is_laundering = 0

    ORDER BY hash(transaction_id), transaction_id

    LIMIT {positive_count}
""").df()

con.close()

if len(negative_df) != positive_count:
    raise RuntimeError("Could not create a balanced validation sample.")

sample = pd.concat(
    [positive_df, negative_df],
    ignore_index=True
)

# Shuffle while retaining a reproducible sample.
sample = sample.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

y = sample[TARGET].to_numpy(dtype=np.int8)

print("Positive examples:", int(y.sum()))
print("Negative examples:", int(len(y) - y.sum()))
print("Total SHAP examples:", len(y))


# ============================================================
# 4. LOAD TRAINED HYBRID MODEL AND PREPROCESSOR
# ============================================================

print("\n[2/6] Loading trained hybrid model...", flush=True)

model = XGBClassifier()
model.load_model(str(MODEL_PATH))

preprocessor = joblib.load(PREPROCESSOR_PATH)

print("Model loaded:", MODEL_PATH.name)
print("Preprocessor loaded:", PREPROCESSOR_PATH.name)


# ============================================================
# 5. TRANSFORM THE SAMPLE
# ============================================================

print("\n[3/6] Transforming validation examples...", flush=True)

X_transformed = preprocessor.transform(
    sample[FEATURES]
)

if sparse.issparse(X_transformed):
    X_transformed = X_transformed.tocsr().astype(np.float32)
else:
    X_transformed = np.asarray(X_transformed, dtype=np.float32)

feature_names = preprocessor.get_feature_names_out()

# Use the exact saved model and sparse-input prediction path.
booster = model.get_booster()
probabilities = model.predict_proba(X_transformed)[:, 1]

if X_transformed.shape[1] != len(feature_names):
    raise RuntimeError("Transformed feature-name count mismatch.")

print("Transformed shape:", X_transformed.shape)
print("Transformed features:", len(feature_names))


# ============================================================
# 6. PRESERVE SPARSE MATRIX AND CALCULATE NATIVE TREE SHAP
#
# Using XGBoost's native TreeSHAP implementation for exact
# consistency with model training in sparse CSR format.
# ============================================================

print("\n[4/6] Calculating native TreeSHAP values with sparse CSR...", flush=True)

# Convert to XGBoost DMatrix for native SHAP calculation
import xgboost as xgb
dmat = xgb.DMatrix(X_transformed)

# Get raw margins and SHAP contributions
raw_margins = booster.predict(dmat, output_margin=True)
contributions = booster.predict(dmat, pred_contribs=True)

# Verify prediction consistency with original sparse-input predictions
print("\n[4.1/6] Verifying prediction consistency...")
original_preds = pd.read_csv(
    REPORTS / "predictions_hybrid_validation.csv"
)

if "score" not in original_preds.columns:
    raise RuntimeError(
        "Expected prediction column 'score' was not found."
    )

current_probs = pd.DataFrame({
    "transaction_id": sample["transaction_id"],
    "current_probability": probabilities
})

combined = current_probs.merge(
    original_preds[["transaction_id", "score"]],
    on="transaction_id",
    how="left",
    validate="one_to_one"
)

if len(combined) != len(sample) or combined["score"].isna().any():
    raise RuntimeError(
        "Some SHAP sample transactions are missing original predictions."
    )

max_diff = np.abs(
    combined["current_probability"] - combined["score"]
).max()

print(f"Maximum prediction difference: {max_diff:.10f}")

if max_diff > 1e-6:
    raise RuntimeError(
        "Sparse-input prediction consistency check failed."
    )

# Verify raw margins convert to the same probabilities.
margin_probabilities = 1.0 / (
    1.0 + np.exp(-np.clip(raw_margins, -700, 700))
)

probability_diff = np.abs(
    probabilities - margin_probabilities
).max()

print(f"Maximum margin/probability difference: {probability_diff:.10f}")

if probability_diff > 1e-6:
    raise RuntimeError(
        "Raw-margin to probability consistency check failed."
    )

# Extract base value and SHAP contributions
base_values = contributions[:, -1]  # Last column is base value
shap_values = contributions[:, :-1]  # Feature contributions

# ============================================================
# 7. VERIFY SHAP ADDITIVITY
# ============================================================
print("\n[4.2/6] Verifying SHAP additivity...")

# Calculate reconstructed raw margins
# Sum the float32 TreeSHAP contributions in float64 precision.
reconstructed_margins = (
    np.sum(
        shap_values.astype(np.float64),
        axis=1,
        dtype=np.float64
    )
    + base_values.astype(np.float64)
)

# Compare against XGBoost's raw output margins.
raw_margins_64 = np.asarray(raw_margins, dtype=np.float64)

additivity_diff = float(
    np.max(np.abs(reconstructed_margins - raw_margins_64))
)

ADDITIVITY_TOLERANCE = 2e-5

print(f"Maximum SHAP additivity difference: {additivity_diff:.10f}")
print(f"Allowed numerical tolerance: {ADDITIVITY_TOLERANCE:.10f}")

if additivity_diff > ADDITIVITY_TOLERANCE:
    raise RuntimeError(
        "SHAP additivity check failed: "
        f"difference={additivity_diff:.10f}"
    )

print("SHAP ADDITIVITY CHECK PASSED.")

print("\nSHAP calculation completed.")
print("SHAP matrix shape:", shap_values.shape)

# Dense copy is used only for the small visualisation sample.
# Model inference and native TreeSHAP continue using sparse CSR.
if sparse.issparse(X_transformed):
    X_display = X_transformed.toarray()
else:
    X_display = np.asarray(X_transformed)


# ============================================================
# 7. GLOBAL FEATURE IMPORTANCE
# ============================================================

print("\n[5/6] Preparing feature importance...", flush=True)

mean_abs = np.mean(
    np.abs(shap_values),
    axis=0
)

mean_positive = np.mean(
    shap_values[y == 1],
    axis=0
)

mean_negative = np.mean(
    shap_values[y == 0],
    axis=0
)

importance = pd.DataFrame({
    "feature": feature_names,
    "mean_absolute_shap": mean_abs,
    "mean_shap_positive_label": mean_positive,
    "mean_shap_negative_label": mean_negative,
})

importance = importance.sort_values(
    "mean_absolute_shap",
    ascending=False
).reset_index(drop=True)

importance.to_csv(
    SHAP_DIR / "hybrid_shap_feature_importance.csv",
    index=False
)

print("\n===== TOP 20 SHAP FEATURES =====")
print(importance.head(20).to_string(index=False))


# ============================================================
# 8. SHAP SUMMARY BAR PLOT
# ============================================================

plt.figure(figsize=(10, 8))

shap.summary_plot(
    shap_values,
    X_display,
    feature_names=feature_names,
    plot_type="bar",
    max_display=20,
    show=False
)

plt.title(
    "AML Sentinel: Hybrid Model - Mean Absolute SHAP",
    fontsize=13
)

plt.tight_layout()

plt.savefig(
    SHAP_DIR / "hybrid_shap_bar.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 9. SHAP BEESWARM SUMMARY PLOT
# ============================================================

plt.figure(figsize=(11, 9))

shap.summary_plot(
    shap_values,
    X_display,
    feature_names=feature_names,
    max_display=20,
    show=False
)

plt.title(
    "AML Sentinel: Hybrid Model - SHAP Summary",
    fontsize=13
)

plt.tight_layout()

plt.savefig(
    SHAP_DIR / "hybrid_shap_beeswarm.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 10. EXPLAIN ONE POSITIVE VALIDATION TRANSACTION
#
# Select the positive-label transaction with the highest
# model score within our explanation sample.
# ============================================================

print("\n[6/6] Creating individual transaction explanation...", flush=True)

positive_indices = np.where(y == 1)[0]

best_positive_index = positive_indices[
    np.argmax(probabilities[positive_indices])
]

# Verify prediction matches saved validation CSV
selected_id = sample.iloc[best_positive_index]["transaction_id"]
orig_val_pred = pd.read_csv(REPORTS / "predictions_hybrid_validation.csv")
orig_score = orig_val_pred.loc[
    orig_val_pred["transaction_id"] == selected_id,
    "score"
].iloc[0]
current_score = probabilities[best_positive_index]
diff = abs(current_score - orig_score)

if diff > 1e-6:
    raise RuntimeError(
        f"Prediction mismatch for {selected_id}: "
        f"Original={orig_score:.9f}, Current={current_score:.9f}"
    )

# Get SHAP explanation components
individual_base_value = float(base_values[best_positive_index])
shap_array = shap_values[best_positive_index]

# Convert the sparse row to dense for visualization
dense_row = X_display[best_positive_index].flatten()

individual_explanation = shap.Explanation(
    values=shap_array,
    base_values=individual_base_value,
    data=dense_row,
    feature_names=feature_names
)

plt.figure(figsize=(11, 8))

shap.plots.waterfall(
    individual_explanation,
    max_display=15,
    show=False
)

plt.title(
    "AML Sentinel: Individual Validation Transaction",
    fontsize=13
)

plt.tight_layout()

plt.savefig(
    SHAP_DIR / "hybrid_shap_individual.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close()

individual = {
    "transaction_id": str(
        sample.iloc[best_positive_index]["transaction_id"]
    ),
    "actual_label": int(y[best_positive_index]),
    "predicted_probability": float(
        probabilities[best_positive_index]
    ),
    "base_value_raw_output": individual_base_value,
    "top_contributions": [
        {
            "feature": str(feature_names[index]),
            "shap_value": float(shap_values[best_positive_index, index]),
            "feature_value": float(
                X_display[best_positive_index, index]
            ),
        }
        for index in np.argsort(
            np.abs(shap_values[best_positive_index])
        )[::-1][:15]
    ],
}

with open(
    SHAP_DIR / "individual_explanation.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(individual, file, indent=2)


# ============================================================
# 11. SAVE SUMMARY
# ============================================================

summary = {
    "model": "Hybrid XGBoost",
    "model_output_explained": "Raw margin / log-odds",
    "background_method": "Tree-path-dependent",
    "sample_source": "Validation split",
    "sample_selection": (
        "All positive validation transactions and an equal-sized "
        "deterministic sample of negative validation transactions."
    ),
    "sample_size": int(len(sample)),
    "positive_examples": int(np.sum(y)),
    "negative_examples": int(len(y) - np.sum(y)),
    "transformed_feature_count": int(len(feature_names)),
    "individual_example": individual,
    "artifacts": [
        "hybrid_shap_feature_importance.csv",
        "hybrid_shap_bar.png",
        "hybrid_shap_beeswarm.png",
        "hybrid_shap_individual.png",
        "individual_explanation.json",
    ],
}

with open(
    SHAP_DIR / "shap_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=2)

print("\n===== SHAP OUTPUTS =====")

for filename in summary["artifacts"]:
    print(SHAP_DIR / filename)

print("\n===== INDIVIDUAL EXAMPLE =====")
print("Transaction:", individual["transaction_id"])
print("Actual label:", individual["actual_label"])
print(
    "Predicted probability:",
    f"{individual['predicted_probability']:.6f}"
)

print("\nSHAP EXPLAINABILITY COMPLETED.")

