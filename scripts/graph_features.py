from pathlib import Path
from collections import Counter, defaultdict
from bisect import bisect_left
from datetime import datetime, timedelta
import json
import os

import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data/processed/graph_sample.parquet"
OUTPUT_FILE = ROOT / "data/processed/scoring_graph_features.parquet"
REPORT_FILE = ROOT / "reports/graph_feature_summary.json"

load_dotenv(ROOT / ".env")

auth = os.getenv("NEO4J_AUTH")

if not auth or "/" not in auth:
    raise RuntimeError("NEO4J_AUTH missing or invalid.")

username, password = auth.split("/", 1)

URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")


HISTORY_QUERY = """
MATCH (sender:Account)-[:SENT]->
      (t:Transaction {data_role: 'history'})
      -[:RECEIVED_BY]->(receiver:Account)

RETURN
    sender.account_id AS sender_id,
    receiver.account_id AS receiver_id,
    toString(t.timestamp) AS timestamp

ORDER BY t.timestamp
"""


SCORING_QUERY = """
MATCH (sender:Account)-[:SENT]->
      (t:Transaction {data_role: 'scoring'})
      -[:RECEIVED_BY]->(receiver:Account)

RETURN
    t.transaction_id AS transaction_id,
    toString(t.timestamp) AS timestamp,
    sender.account_id AS sender_id,
    receiver.account_id AS receiver_id,
    t.amount_paid AS amount_paid,
    t.payment_currency AS payment_currency,
    t.payment_format AS payment_format,
    t.is_self_transfer AS is_self_transfer

ORDER BY t.timestamp, t.transaction_id
"""


def parse_timestamp(value):
    return datetime.fromisoformat(value)


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    # Account-level historical statistics.
    incoming_count = Counter()
    outgoing_count = Counter()

    unique_receivers = defaultdict(set)
    unique_senders = defaultdict(set)

    historical_pairs = set()
    incoming_times = defaultdict(list)

    print("\n===== STEP 1: EXTRACT HISTORICAL GRAPH =====")

    driver = GraphDatabase.driver(
        URI,
        auth=(username, password),
        max_connection_pool_size=5
    )

    try:
        driver.verify_connectivity()

        with driver.session(database=DATABASE) as session:

            result = session.run(HISTORY_QUERY)

            history_count = 0

            for record in result:

                sender = record["sender_id"]
                receiver = record["receiver_id"]
                timestamp = parse_timestamp(record["timestamp"])

                # Transaction-level graph degrees.
                outgoing_count[sender] += 1
                incoming_count[receiver] += 1

                # Self-transfers do not represent external counterparties.
                if sender != receiver:

                    unique_receivers[sender].add(receiver)
                    unique_senders[receiver].add(sender)

                    historical_pairs.add((sender, receiver))

                    # Used for rapid pass-through detection.
                    incoming_times[receiver].append(timestamp)

                history_count += 1

        print(f"Historical transactions: {history_count:,}")
        print(f"Accounts with historical activity: "
              f"{len(set(incoming_count) | set(outgoing_count)):,}")

        # Sort inbound events for efficient time-window calculations.
        for account in incoming_times:
            incoming_times[account].sort()

        print("\n===== STEP 2: EXTRACT SCORING TRANSACTIONS =====")

        features = []

        with driver.session(database=DATABASE) as session:

            result = session.run(SCORING_QUERY)

            for record in result:

                transaction_id = record["transaction_id"]
                timestamp = parse_timestamp(record["timestamp"])

                sender = record["sender_id"]
                receiver = record["receiver_id"]

                is_self_transfer = bool(
                    record["is_self_transfer"]
                )

                # Account-level historical activity.
                sender_in = incoming_count[sender]
                sender_out = outgoing_count[sender]

                receiver_in = incoming_count[receiver]
                receiver_out = outgoing_count[receiver]

                # External counterparty counts.
                sender_unique_receivers = len(
                    unique_receivers[sender]
                )

                receiver_unique_senders = len(
                    unique_senders[receiver]
                )

                # Has this sender previously paid this receiver?
                if is_self_transfer:
                    new_counterparty_flag = 0
                else:
                    new_counterparty_flag = int(
                        (sender, receiver) not in historical_pairs
                    )

                # External money received by sender in prior 60 minutes.
                times = incoming_times[sender]

                lower_bound = timestamp - timedelta(minutes=60)

                left = bisect_left(times, lower_bound)
                right = bisect_left(times, timestamp)

                incoming_last_60m = right - left

                sender_recent_inflow_flag = int(
                    incoming_last_60m > 0
                )

                features.append({

                    "transaction_id": transaction_id,
                    "timestamp": timestamp,

                    "from_account_id": sender,
                    "to_account_id": receiver,

                    "amount_paid": record["amount_paid"],
                    "payment_currency": record["payment_currency"],
                    "payment_format": record["payment_format"],

                    "is_self_transfer": is_self_transfer,

                    "sender_in_degree": sender_in,
                    "sender_out_degree": sender_out,

                    "receiver_in_degree": receiver_in,
                    "receiver_out_degree": receiver_out,

                    "sender_unique_receivers":
                        sender_unique_receivers,

                    "receiver_unique_senders":
                        receiver_unique_senders,

                    "new_counterparty_flag":
                        new_counterparty_flag,

                    "sender_incoming_tx_count_60m":
                        incoming_last_60m,

                    "sender_recent_inflow_flag":
                        sender_recent_inflow_flag
                })

        print(f"Scoring transactions extracted: {len(features):,}")

    finally:
        driver.close()

    print("\n===== STEP 3: VALIDATE AND JOIN LABELS =====")

    graph_df = pd.DataFrame(features)

    if graph_df.empty:
        raise RuntimeError("No scoring features were extracted.")

    if graph_df["transaction_id"].duplicated().any():
        raise RuntimeError("Duplicate transaction IDs in feature output.")

    # Load original labels separately.
    # Labels are targets for evaluation, never graph features.
    source_df = pd.read_parquet(
        INPUT_FILE,
        columns=["transaction_id", "is_laundering", "data_role"]
    )

    labels = source_df[
        source_df["data_role"] == "scoring"
    ][["transaction_id", "is_laundering"]]

    final_df = graph_df.merge(
        labels,
        on="transaction_id",
        how="left",
        validate="one_to_one"
    )

    if final_df["is_laundering"].isna().any():
        raise RuntimeError("Some scoring transactions have missing labels.")

    if len(final_df) != len(labels):
        raise RuntimeError("Feature and label row counts differ.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    final_df.to_parquet(
        OUTPUT_FILE,
        index=False,
        compression="zstd"
    )

    print("\n===== STEP 4: FEATURE SUMMARY =====")

    graph_columns = [
        "sender_in_degree",
        "sender_out_degree",
        "receiver_in_degree",
        "receiver_out_degree",
        "sender_unique_receivers",
        "receiver_unique_senders",
        "new_counterparty_flag",
        "sender_incoming_tx_count_60m",
        "sender_recent_inflow_flag"
    ]

    print(final_df[graph_columns].describe().round(3))

    print("\n===== KEY FEATURE COUNTS =====")

    print(
        "New counterparties:",
        int(final_df["new_counterparty_flag"].sum())
    )

    print(
        "Rapid pass-through candidates:",
        int(final_df["sender_recent_inflow_flag"].sum())
    )

    print(
        "Self-transfers:",
        int(final_df["is_self_transfer"].sum())
    )

    print(
        "Positive labels (evaluation only):",
        int(final_df["is_laundering"].sum())
    )

    summary = {
        "historical_transactions": history_count,
        "scoring_transactions": len(final_df),
        "positive_labels_evaluation_only": int(
            final_df["is_laundering"].sum()
        ),
        "unique_transaction_ids": int(
            final_df["transaction_id"].nunique()
        ),
        "new_counterparty_count": int(
            final_df["new_counterparty_flag"].sum()
        ),
        "rapid_pass_through_count": int(
            final_df["sender_recent_inflow_flag"].sum()
        ),
        "self_transfer_count": int(
            final_df["is_self_transfer"].sum()
        ),
        "graph_feature_columns": graph_columns
    }

    REPORT_FILE.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n===== OUTPUT FILES =====")
    print(OUTPUT_FILE)
    print(f"File size: {OUTPUT_FILE.stat().st_size / 1024**2:.2f} MB")

    print(REPORT_FILE)

    print("\nGRAPH FEATURE ENGINEERING COMPLETED.")


if __name__ == "__main__":
    main()
