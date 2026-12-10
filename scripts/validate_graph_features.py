from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/processed/graph_sample.parquet"
FEATURES = ROOT / "data/processed/scoring_graph_features.parquet"

graph_features = [
    "sender_in_degree",
    "sender_out_degree",
    "receiver_in_degree",
    "receiver_out_degree",
    "sender_unique_receivers",
    "receiver_unique_senders",
    "new_counterparty_flag",
    "sender_incoming_tx_count_60m",
    "sender_recent_inflow_flag",
]

print("Loading datasets...")

df = pd.read_parquet(FEATURES)
source = pd.read_parquet(SOURCE)

expected = source[source["data_role"] == "scoring"].copy()

print("\n===== 1. ROW VALIDATION =====")

assert len(df) == len(expected)
assert df["transaction_id"].is_unique
assert set(df["transaction_id"]) == set(expected["transaction_id"])

print("Scoring transactions:", len(df))
print("Unique transaction IDs:", df["transaction_id"].nunique())

print("\n===== 2. TARGET VALIDATION =====")

check = df[["transaction_id", "is_laundering"]].merge(
    expected[["transaction_id", "is_laundering"]],
    on="transaction_id",
    suffixes=("_feature", "_source"),
    validate="one_to_one"
)

assert (
    check["is_laundering_feature"]
    == check["is_laundering_source"]
).all()

print("Positive labels:", int(df["is_laundering"].sum()))
print("Label matching: PASSED")

print("\n===== 3. FEATURE VALIDATION =====")

assert all(column in df.columns for column in graph_features)

assert df[graph_features].notna().all().all()

assert np.isfinite(
    df[graph_features].to_numpy(dtype=float)
).all()

for column in graph_features:
    assert (df[column] >= 0).all(), column

for column in [
    "new_counterparty_flag",
    "sender_recent_inflow_flag",
]:
    assert set(df[column].unique()).issubset({0, 1})

print("All nine graph features are present.")
print("No missing or invalid feature values.")
print("Binary features validated.")

print("\n===== 4. SELF-TRANSFER VALIDATION =====")

calculated = (
    df["from_account_id"] == df["to_account_id"]
)

assert (calculated == df["is_self_transfer"]).all()

print("Self-transfers:", int(calculated.sum()))

print("\n===== 5. FEATURE STATISTICS BY LABEL =====")

print(
    df.groupby("is_laundering")[graph_features]
      .agg(["mean", "median"])
      .round(3)
      .to_string()
)

print("\n===== 6. DATASET LEAKAGE CHECK =====")

assert "is_laundering" not in graph_features

print("Target label excluded from graph feature list.")

print("\nALL GRAPH FEATURE VALIDATIONS PASSED.")

