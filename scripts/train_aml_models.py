from pathlib import Path
import csv
import gc
import json
import time

import duckdb
import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBClassifier


# ============================================================
# 1. PROJECT PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/ml_features.parquet"
TRAIN_SAMPLE = ROOT / "data/processed/train_sample.parquet"

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

TEMP_DIR = Path.home() / "aml_sentinel_duckdb_temp"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)

NEGATIVES_PER_POSITIVE = 50
RANDOM_SEED = 42
BATCH_VECTORS = 24

if not INPUT.exists():
    raise FileNotFoundError(f"Feature dataset not found: {INPUT}")


# ============================================================
# 2. DEFINE MODEL FEATURES
# ============================================================

# Transaction-level numerical features.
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

# Transaction-level categorical features.
CATEGORICAL = [
    "payment_currency",
    "receiving_currency",
    "payment_format",
]

# Historical graph and account-behaviour features.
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

TABULAR_FEATURES = NUMERIC_BASE + CATEGORICAL

HYBRID_FEATURES = (
    NUMERIC_BASE + GRAPH_FEATURES + CATEGORICAL
)

TARGET = "is_laundering"


# ============================================================
# 3. DUCKDB HELPERS
# ============================================================

def create_duckdb_connection():
    con = duckdb.connect()
    con.execute("SET memory_limit = '768MB'")
    con.execute("SET threads = 1")
    con.execute("SET preserve_insertion_order = false")
    con.execute("SET max_temp_directory_size = '50GB'")
    con.execute(
        f"SET temp_directory = '{TEMP_DIR.as_posix()}'"
    )
    return con


def sql_path(path):
    return str(path).replace("'", "''")


def quote_columns(columns):
    return ", ".join(f'"{name}"' for name in columns)


# ============================================================
# 4. PREPARE THE TRAINING SAMPLE
#
# Keep all positive training rows.
# Select 50 negative rows for every positive row.
#
# Validation and test are NOT downsampled.
# ============================================================

print("\n===== AML SENTINEL MODEL TRAINING =====", flush=True)
print("Input:", INPUT, flush=True)

con = create_duckdb_connection()

try:
    counts = con.execute(f"""
        SELECT
            COUNT(*) AS total,
            SUM(is_laundering) AS positives,
            COUNT(*) - SUM(is_laundering) AS negatives

        FROM read_parquet('{sql_path(INPUT)}')

        WHERE data_split = 'train'
    """).fetchone()

    train_total = int(counts[0])
    positive_count = int(counts[1])
    negative_count = int(counts[2])

    if positive_count == 0:
        raise RuntimeError("No positive training examples found.")

    negative_sample_count = (
        positive_count * NEGATIVES_PER_POSITIVE
    )

    if negative_sample_count > negative_count:
        raise RuntimeError(
            "Not enough negative examples for the requested ratio."
        )

    print("\n===== ORIGINAL TRAINING SPLIT =====")
    print("Transactions:", f"{train_total:,}")
    print("Positive examples:", f"{positive_count:,}")
    print("Negative examples:", f"{negative_count:,}")
    print(
        "Original negative-to-positive ratio:",
        f"{negative_count / positive_count:.2f}:1"
    )

    if TRAIN_SAMPLE.exists():
        TRAIN_SAMPLE.unlink()

    selected_features = (
        NUMERIC_BASE + GRAPH_FEATURES + CATEGORICAL
    )

    sample_columns = selected_features + [TARGET]
    sample_sql = quote_columns(sample_columns)

    print("\nPreparing deterministic 50:1 training sample...", flush=True)

    con.execute(f"""
        COPY (

            WITH train_rows AS (

                SELECT
                    transaction_id,
                    {sample_sql}

                FROM read_parquet('{sql_path(INPUT)}')

                WHERE data_split = 'train'
            ),

            positive_rows AS (

                SELECT {sample_sql}

                FROM train_rows

                WHERE is_laundering = 1
            ),

            negative_rows AS (

                SELECT {sample_sql}

                FROM train_rows

                WHERE is_laundering = 0

                ORDER BY
                    hash(transaction_id),
                    transaction_id

                LIMIT {negative_sample_count}
            )

            SELECT * FROM positive_rows

            UNION ALL

            SELECT * FROM negative_rows

        ) TO '{sql_path(TRAIN_SAMPLE)}'

        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    sample_summary = con.execute(f"""
        SELECT
            COUNT(*) AS rows,
            SUM(is_laundering) AS positives,
            COUNT(*) - SUM(is_laundering) AS negatives

        FROM read_parquet('{sql_path(TRAIN_SAMPLE)}')
    """).fetchone()

    sample_rows = int(sample_summary[0])
    sample_positives = int(sample_summary[1])
    sample_negatives = int(sample_summary[2])

    print("\n===== TRAINING SAMPLE =====")
    print("Total rows:", f"{sample_rows:,}")
    print("Positive examples:", f"{sample_positives:,}")
    print("Negative examples:", f"{sample_negatives:,}")
    print(
        "Negative-to-positive ratio:",
        f"{sample_negatives / sample_positives:.2f}:1"
    )
    print(
        "Sample file size:",
        f"{TRAIN_SAMPLE.stat().st_size / 1024**2:.2f} MB"
    )

    if sample_positives != positive_count:
        raise RuntimeError(
            "Not all positive training examples were retained."
        )

    if sample_negatives != negative_sample_count:
        raise RuntimeError(
            "The negative sample count is incorrect."
        )

    print("\nLoading training sample into memory...", flush=True)

    train_df = con.execute(f"""
        SELECT {sample_sql}

        FROM read_parquet('{sql_path(TRAIN_SAMPLE)}')
    """).df()

finally:
    con.close()


# ============================================================
# 5. MATRIX CONVERSION
# ============================================================

def to_float32_matrix(matrix):
    if sparse.issparse(matrix):
        return matrix.tocsr().astype(np.float32)

    return np.asarray(matrix, dtype=np.float32)


# ============================================================
# 6. BUILD THE PREPROCESSOR
#
# Numeric features:
#   Missing values are replaced with the training median.
#
# Categorical features:
#   One-hot encoded.
#   Previously unseen validation/test categories are ignored.
#
# The preprocessor is fitted ONLY on the training sample.
# ============================================================

def build_preprocessor(numeric_features):

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "one_hot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
                dtype=np.float32
            )
        )
    ])

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_features
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0
    )


# ============================================================
# 7. EVALUATION METRICS
# ============================================================

def choose_threshold_on_validation(y_true, scores):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        scores
    )

    if len(thresholds) == 0:
        raise RuntimeError(
            "Could not calculate a validation threshold."
        )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(
            precision[:-1] + recall[:-1],
            1e-12
        )
    )

    best_index = int(np.argmax(f1_values))

    return float(thresholds[best_index])


def top_k_metrics(y_true, scores):

    total = len(y_true)
    total_positives = int(np.sum(y_true))
    prevalence = float(np.mean(y_true))

    results = {}

    for fraction in [0.001, 0.005, 0.01]:

        k = max(1, int(np.ceil(total * fraction)))

        top_indices = np.argpartition(
            scores,
            -k
        )[-k:]

        true_positives = int(
            np.sum(y_true[top_indices])
        )

        precision_at_k = true_positives / k

        recall_at_k = (
            true_positives / total_positives
            if total_positives > 0
            else 0.0
        )

        lift_at_k = (
            precision_at_k / prevalence
            if prevalence > 0
            else 0.0
        )

        results[f"top_{fraction * 100:.1f}_percent"] = {
            "k": k,
            "true_positives_found": true_positives,
            "precision_at_k": float(precision_at_k),
            "recall_at_k": float(recall_at_k),
            "lift_at_k": float(lift_at_k),
        }

    return results


def calculate_metrics(y_true, scores, threshold):

    predicted = (scores >= threshold).astype(np.int8)

    return {
        "transactions": int(len(y_true)),
        "positive_examples": int(np.sum(y_true)),
        "positive_rate_pct": float(np.mean(y_true) * 100),

        "pr_auc_average_precision": float(
            average_precision_score(y_true, scores)
        ),

        "roc_auc": float(
            roc_auc_score(y_true, scores)
        ),

        "threshold": float(threshold),

        "precision": float(
            precision_score(
                y_true,
                predicted,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predicted,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                predicted,
                zero_division=0
            )
        ),

        "alerts_generated": int(np.sum(predicted)),

        "true_positives": int(
            np.sum((predicted == 1) & (y_true == 1))
        ),

        "false_positives": int(
            np.sum((predicted == 1) & (y_true == 0))
        ),

        "top_k": top_k_metrics(y_true, scores),
    }


# ============================================================
# 8. STREAM VALIDATION AND TEST DATA
#
# fetch_df_chunk reads small batches instead of loading the
# complete validation/test datasets into memory.
# ============================================================

def evaluate_in_batches(
    model_name,
    model,
    preprocessor,
    feature_columns
):

    print(
        f"\nScoring validation and test: {model_name}",
        flush=True
    )

    all_columns = list(dict.fromkeys(
        [
            "transaction_id",
            "timestamp",
            "data_split",
            TARGET
        ] + feature_columns
    ))

    query_columns = quote_columns(all_columns)

    eval_con = create_duckdb_connection()

    cursor = eval_con.execute(f"""
        SELECT {query_columns}

        FROM read_parquet('{sql_path(INPUT)}')

        WHERE data_split IN ('validation', 'test')
    """)

    labels = {
        "validation": [],
        "test": [],
    }

    scores = {
        "validation": [],
        "test": [],
    }

    output_handles = {}
    output_writers = {}

    for split in ["validation", "test"]:

        output_path = (
            REPORTS_DIR /
            f"predictions_{model_name}_{split}.csv"
        )

        handle = open(
            output_path,
            "w",
            newline="",
            encoding="utf-8"
        )

        writer = csv.writer(handle)

        writer.writerow([
            "transaction_id",
            "timestamp",
            "is_laundering",
            "score",
        ])

        output_handles[split] = handle
        output_writers[split] = writer

    batch_number = 0

    try:

        while True:

            batch_df = cursor.fetch_df_chunk(
                vectors_per_chunk=BATCH_VECTORS
            )

            if batch_df is None or batch_df.empty:
                break

            batch_number += 1

            for split in ["validation", "test"]:

                subset = batch_df.loc[
                    batch_df["data_split"] == split
                ]

                if subset.empty:
                    continue

                X_batch = preprocessor.transform(
                    subset[feature_columns]
                )

                X_batch = to_float32_matrix(X_batch)

                batch_scores = model.predict_proba(
                    X_batch
                )[:, 1].astype(np.float32)

                batch_labels = subset[TARGET].to_numpy(
                    dtype=np.int8
                )

                labels[split].append(batch_labels)
                scores[split].append(batch_scores)

                transaction_ids = (
                    subset["transaction_id"]
                    .astype(str)
                    .tolist()
                )

                timestamps = (
                    pd.to_datetime(subset["timestamp"])
                    .dt.strftime("%Y-%m-%d %H:%M:%S")
                    .tolist()
                )

                output_writers[split].writerows(
                    zip(
                        transaction_ids,
                        timestamps,
                        batch_labels.tolist(),
                        batch_scores.tolist(),
                    )
                )

            if batch_number % 10 == 0:
                print(
                    f"  Processed {batch_number} batches...",
                    flush=True
                )

    finally:

        for handle in output_handles.values():
            handle.close()

        eval_con.close()

    combined = {}

    for split in ["validation", "test"]:

        if not labels[split]:
            raise RuntimeError(
                f"No rows were scored for split: {split}"
            )

        combined[split] = {
            "y": np.concatenate(labels[split]),
            "scores": np.concatenate(scores[split]),
        }

    return combined


# ============================================================
# 9. TRAIN ONE MODEL
# ============================================================

def train_and_evaluate_model(
    model_name,
    feature_columns
):

    print("\n" + "=" * 60)
    print("TRAINING MODEL:", model_name.upper())
    print("=" * 60)

    start_time = time.time()

    categorical_features = [
        name for name in feature_columns
        if name in CATEGORICAL
    ]

    numeric_features = [
        name for name in feature_columns
        if name not in CATEGORICAL
    ]

    preprocessor = build_preprocessor(
        numeric_features
    )

    print("\nFitting feature preprocessor...", flush=True)

    X_train = preprocessor.fit_transform(
        train_df[feature_columns]
    )

    X_train = to_float32_matrix(X_train)

    y_train = train_df[TARGET].to_numpy(
        dtype=np.int8
    )

    print("Training matrix shape:", X_train.shape)
    print("Training positives:", int(y_train.sum()))
    print(
        "Training positive rate:",
        f"{np.mean(y_train) * 100:.4f}%"
    )

    print("\nTraining XGBoost...", flush=True)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        device="cpu",
        n_jobs=2,
        max_bin=128,
        scale_pos_weight=1.0,
        random_state=RANDOM_SEED,
        verbosity=0,
    )

    model.fit(
        X_train,
        y_train,
        verbose=False
    )

    model_path = MODELS_DIR / f"aml_{model_name}_xgb.json"
    preprocessor_path = (
        MODELS_DIR / f"aml_{model_name}_preprocessor.joblib"
    )

    model.save_model(str(model_path))
    joblib.dump(preprocessor, preprocessor_path)

    print("Model saved:", model_path)
    print("Preprocessor saved:", preprocessor_path)

    # Map XGBoost's f0, f1, ... names to the actual
    # transformed feature names.
    transformed_names = (
        preprocessor.get_feature_names_out()
    )

    raw_importance = model.get_booster().get_score(
        importance_type="gain"
    )

    importance_rows = []

    for key, value in raw_importance.items():

        if key.startswith("f") and key[1:].isdigit():

            index = int(key[1:])

            if index < len(transformed_names):

                importance_rows.append({
                    "feature": str(transformed_names[index]),
                    "gain": float(value),
                })

    importance_rows.sort(
        key=lambda item: item["gain"],
        reverse=True
    )

    # Release the training matrix before batch scoring.
    del X_train
    gc.collect()

    scored = evaluate_in_batches(
        model_name,
        model,
        preprocessor,
        feature_columns
    )

    validation_y = scored["validation"]["y"]
    validation_scores = scored["validation"]["scores"]

    test_y = scored["test"]["y"]
    test_scores = scored["test"]["scores"]

    # Threshold is selected ONLY on validation.
    threshold = choose_threshold_on_validation(
        validation_y,
        validation_scores
    )

    validation_metrics = calculate_metrics(
        validation_y,
        validation_scores,
        threshold
    )

    test_metrics = calculate_metrics(
        test_y,
        test_scores,
        threshold
    )

    elapsed = time.time() - start_time

    print("\n===== VALIDATION RESULTS =====")
    print(
        json.dumps(
            validation_metrics,
            indent=2
        )
    )

    print("\n===== TEST RESULTS =====")
    print(
        json.dumps(
            test_metrics,
            indent=2
        )
    )

    print(
        f"\nTraining and evaluation elapsed: {elapsed:.1f} seconds"
    )

    del model
    del preprocessor
    gc.collect()

    return {
        "feature_count_before_encoding": len(feature_columns),
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "selected_validation_threshold": threshold,
        "validation": validation_metrics,
        "test": test_metrics,
        "top_20_features_by_gain": importance_rows[:20],
        "artifacts": {
            "model": str(model_path),
            "preprocessor": str(preprocessor_path),
            "validation_predictions": str(
                REPORTS_DIR /
                f"predictions_{model_name}_validation.csv"
            ),
            "test_predictions": str(
                REPORTS_DIR /
                f"predictions_{model_name}_test.csv"
            ),
        },
        "elapsed_seconds": round(elapsed, 2),
    }


# ============================================================
# 10. RUN BOTH MODELS
# ============================================================

print("\n===== MODEL A: TABULAR ONLY =====", flush=True)

tabular_results = train_and_evaluate_model(
    "tabular",
    TABULAR_FEATURES
)

gc.collect()

print("\n===== MODEL B: TABULAR + GRAPH =====", flush=True)

hybrid_results = train_and_evaluate_model(
    "hybrid",
    HYBRID_FEATURES
)

# ============================================================
# 11. SAVE THE MODEL COMPARISON
# ============================================================

comparison = {
    "project": "AML Sentinel",
    "input_dataset": str(INPUT),

    "training_sampling": {
        "method": (
            "All positive training transactions plus a "
            "deterministic sample of negative transactions."
        ),
        "negative_to_positive_ratio": NEGATIVES_PER_POSITIVE,
        "positive_examples": sample_positives,
        "negative_examples": sample_negatives,
        "total_training_examples": sample_rows,
        "random_seed": RANDOM_SEED,
        "scale_pos_weight": 1.0,
        "validation_and_test_downsampled": False,
    },

    "model_configuration": {
        "algorithm": "XGBoost",
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "tree_method": "hist",
        "device": "cpu",
        "n_jobs": 2,
        "max_bin": 128,
    },

    "threshold_selection": (
        "Maximum F1 on the validation split. "
        "The same threshold is applied to the test split."
    ),

    "test_set_caveat": (
        "Aggregate test-label feature diagnostics were examined "
        "before model training. Therefore, the test results should "
        "not be described as a completely blind holdout."
    ),

    "models": {
        "tabular_only": tabular_results,
        "tabular_plus_graph": hybrid_results,
    },
}

report_path = REPORTS_DIR / "model_comparison.json"

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(
        comparison,
        file,
        indent=2,
        default=str
    )

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

for model_name, result in [
    ("TABULAR", tabular_results),
    ("HYBRID", hybrid_results),
]:

    test = result["test"]

    print(f"\n{model_name}")
    print(
        "PR-AUC:",
        f"{test['pr_auc_average_precision']:.6f}"
    )
    print(
        "ROC-AUC:",
        f"{test['roc_auc']:.6f}"
    )
    print(
        "Precision:",
        f"{test['precision']:.6f}"
    )
    print(
        "Recall:",
        f"{test['recall']:.6f}"
    )
    print(
        "F1:",
        f"{test['f1']:.6f}"
    )

    for label, values in test["top_k"].items():

        print(
            label,
            "| Precision:",
            f"{values['precision_at_k']:.6f}",
            "| Recall:",
            f"{values['recall_at_k']:.6f}",
            "| Lift:",
            f"{values['lift_at_k']:.2f}"
        )

print("\nComparison report:", report_path)
print("\nMODEL TRAINING AND EVALUATION COMPLETED.")
