from pathlib import Path
import json
import duckdb

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/ml_transactions.parquet"
OUTPUT = ROOT / "data/processed/ml_features.parquet"
OUTPUT_TMP = ROOT / "data/processed/ml_features.parquet.tmp"
REPORT = ROOT / "reports/ml_feature_summary.json"

TEMP_DIR = Path.home() / "aml_sentinel_duckdb_temp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)

if not INPUT.exists():
    raise FileNotFoundError(
        f"Input dataset not found: {INPUT}"
    )

if OUTPUT_TMP.exists():
    OUTPUT_TMP.unlink()

con = duckdb.connect()

# Conservative settings for the WSL environment.
con.execute("SET memory_limit = '768MB'")
con.execute("SET threads = 1")
con.execute("SET preserve_insertion_order = false")
con.execute("SET max_temp_directory_size = '50GB'")
con.execute(
    f"SET temp_directory = '{TEMP_DIR.as_posix()}'"
)

input_path = str(INPUT).replace("'", "''")
output_tmp_path = str(OUTPUT_TMP).replace("'", "''")

# These features are calculated without using the laundering label.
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

print("===== AML SENTINEL: FEATURE ENGINEERING =====", flush=True)
print("Input:", INPUT, flush=True)
print("Output:", OUTPUT, flush=True)

try:
    # ---------------------------------------------------------
    # 1. Read the prepared transaction dataset.
    # ---------------------------------------------------------

    print("\n[1/7] Reading transaction dataset...", flush=True)

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW base AS
        SELECT *
        FROM read_parquet('{input_path}')
    """)

    # ---------------------------------------------------------
    # 2. Create account-level events.
    #
    # Every transaction creates:
    #   - one outgoing event for the sender
    #   - one incoming event for the receiver
    #
    # The laundering label is deliberately not included.
    # ---------------------------------------------------------

    print("[2/7] Creating account activity events...", flush=True)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE account_events AS

        SELECT
            timestamp,
            from_account_id AS account_id,
            to_account_id AS counterparty_id,
            'out' AS direction,
            from_account_id = to_account_id AS is_self_transfer

        FROM base

        UNION ALL

        SELECT
            timestamp,
            to_account_id AS account_id,
            from_account_id AS counterparty_id,
            'in' AS direction,
            from_account_id = to_account_id AS is_self_transfer

        FROM base
    """)

    event_count = con.execute("""
        SELECT COUNT(*) FROM account_events
    """).fetchone()[0]

    print(
        f"Account events created: {event_count:,}",
        flush=True
    )

    # ---------------------------------------------------------
    # 3. Find when each account first interacted with each
    #    external counterparty, separately for incoming and
    #    outgoing directions.
    #
    #    Self-transfers are excluded from unique counterparties.
    # ---------------------------------------------------------

    print(
        "[3/7] Finding first-seen account relationships...",
        flush=True
    )

    con.execute("""
        CREATE OR REPLACE TEMP TABLE first_counterparty AS

        SELECT
            account_id,
            direction,
            counterparty_id,
            MIN(timestamp) AS first_seen_at

        FROM account_events

        WHERE NOT is_self_transfer

        GROUP BY
            account_id,
            direction,
            counterparty_id
    """)

    # Group newly observed counterparties by their first-seen
    # timestamp, then calculate the cumulative number observed.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE unique_counterparty_changes AS

        SELECT
            account_id,
            direction,
            first_seen_at,
            COUNT(*) AS new_counterparties

        FROM first_counterparty

        GROUP BY
            account_id,
            direction,
            first_seen_at
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE unique_counterparty_snapshots AS

        SELECT
            account_id,
            direction,
            first_seen_at,

            SUM(new_counterparties) OVER (
                PARTITION BY account_id, direction
                ORDER BY first_seen_at
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) AS unique_counterparties_seen

        FROM unique_counterparty_changes
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE unique_out_snapshots AS

        SELECT
            account_id,
            first_seen_at,
            unique_counterparties_seen

        FROM unique_counterparty_snapshots

        WHERE direction = 'out'
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE unique_in_snapshots AS

        SELECT
            account_id,
            first_seen_at,
            unique_counterparties_seen

        FROM unique_counterparty_snapshots

        WHERE direction = 'in'
    """)

    # ---------------------------------------------------------
    # 4. Calculate rolling account activity.
    #
    #    The window ends one second before the current timestamp.
    #    Therefore, transactions at the same timestamp cannot
    #    influence one another's features.
    # ---------------------------------------------------------

    print(
        "[4/7] Calculating 24-hour and 60-minute activity...",
        flush=True
    )

    con.execute("""
        CREATE OR REPLACE TEMP TABLE account_activity AS

        SELECT

            account_id,
            timestamp,

            COUNT(*) FILTER (
                WHERE direction = 'out'
            ) OVER (
                PARTITION BY account_id
                ORDER BY timestamp
                RANGE BETWEEN
                    INTERVAL 24 HOURS PRECEDING
                    AND INTERVAL 1 SECOND PRECEDING
            ) AS outgoing_count_24h,

            COUNT(*) FILTER (
                WHERE direction = 'in'
            ) OVER (
                PARTITION BY account_id
                ORDER BY timestamp
                RANGE BETWEEN
                    INTERVAL 24 HOURS PRECEDING
                    AND INTERVAL 1 SECOND PRECEDING
            ) AS incoming_count_24h,

            COUNT(*) FILTER (
                WHERE direction = 'out'
            ) OVER (
                PARTITION BY account_id
                ORDER BY timestamp
                RANGE BETWEEN
                    INTERVAL 60 MINUTES PRECEDING
                    AND INTERVAL 1 SECOND PRECEDING
            ) AS outgoing_count_60m,

            COUNT(*) FILTER (
                WHERE direction = 'in'
            ) OVER (
                PARTITION BY account_id
                ORDER BY timestamp
                RANGE BETWEEN
                    INTERVAL 60 MINUTES PRECEDING
                    AND INTERVAL 1 SECOND PRECEDING
            ) AS incoming_count_60m,

            COUNT(*) FILTER (
                WHERE direction = 'in'
                  AND NOT is_self_transfer
            ) OVER (
                PARTITION BY account_id
                ORDER BY timestamp
                RANGE BETWEEN
                    INTERVAL 60 MINUTES PRECEDING
                    AND INTERVAL 1 SECOND PRECEDING
            ) AS incoming_external_count_60m

        FROM account_events
    """)

    # The event table is no longer needed.
    con.execute("DROP TABLE account_events")

    # ---------------------------------------------------------
    # 5. Build one account snapshot per account and timestamp.
    #
    #    ASOF joins retrieve the latest first-seen relationship
    #    strictly before each snapshot timestamp.
    # ---------------------------------------------------------

    print(
        "[5/7] Building historical account snapshots...",
        flush=True
    )

    con.execute("""
        CREATE OR REPLACE TEMP TABLE account_snapshots AS

        SELECT

            a.account_id,
            a.timestamp,

            a.outgoing_count_24h,
            a.incoming_count_24h,
            a.outgoing_count_60m,
            a.incoming_count_60m,
            a.incoming_external_count_60m,

            COALESCE(
                u.unique_counterparties_seen,
                0
            ) AS unique_outgoing_counterparties_prior,

            COALESCE(
                i.unique_counterparties_seen,
                0
            ) AS unique_incoming_counterparties_prior

        FROM (

            SELECT DISTINCT
                account_id,
                timestamp,
                outgoing_count_24h,
                incoming_count_24h,
                outgoing_count_60m,
                incoming_count_60m,
                incoming_external_count_60m

            FROM account_activity

        ) a

        ASOF LEFT JOIN unique_out_snapshots u

            ON a.account_id = u.account_id
           AND a.timestamp > u.first_seen_at

        ASOF LEFT JOIN unique_in_snapshots i

            ON a.account_id = i.account_id
           AND a.timestamp > i.first_seen_at
    """)

    # Release intermediate tables that are no longer required.
    con.execute("DROP TABLE account_activity")
    con.execute("DROP TABLE unique_counterparty_changes")
    con.execute("DROP TABLE unique_counterparty_snapshots")
    con.execute("DROP TABLE unique_out_snapshots")
    con.execute("DROP TABLE unique_in_snapshots")

    # ---------------------------------------------------------
    # 6. Combine transaction, sender and receiver features.
    #
    #    Warm-up rows contribute to historical features but are
    #    not included in the final model dataset.
    # ---------------------------------------------------------

    print(
        "[6/7] Combining transaction and graph features...",
        flush=True
    )

    con.execute(f"""
        COPY (

            SELECT

                b.transaction_id,
                b.timestamp,
                b.data_split,

                b.from_bank,
                b.from_account_id,
                b.to_bank,
                b.to_account_id,

                b.amount_paid,
                b.payment_currency,
                b.amount_received,
                b.receiving_currency,
                b.payment_format,

                b.is_laundering,

                -- Transaction-level features

                LN(1 + b.amount_paid)
                    AS log_amount_paid,

                LN(1 + b.amount_received)
                    AS log_amount_received,

                CASE
                    WHEN b.payment_currency = b.receiving_currency
                     AND b.amount_received > 0
                    THEN b.amount_paid / b.amount_received
                    ELSE NULL
                END AS amount_paid_received_ratio,

                CASE
                    WHEN b.payment_currency = b.receiving_currency
                    THEN 1 ELSE 0
                END AS same_currency_flag,

                CASE
                    WHEN b.from_bank <> b.to_bank
                    THEN 1 ELSE 0
                END AS cross_bank_flag,

                CASE
                    WHEN b.from_account_id = b.to_account_id
                    THEN 1 ELSE 0
                END AS is_self_transfer_flag,

                EXTRACT(HOUR FROM b.timestamp)::INTEGER
                    AS transaction_hour,

                EXTRACT(DOW FROM b.timestamp)::INTEGER
                    AS transaction_day_of_week,

                CASE
                    WHEN EXTRACT(DOW FROM b.timestamp) IN (0, 6)
                    THEN 1 ELSE 0
                END AS is_weekend_flag,

                -- Sender historical activity

                COALESCE(s.outgoing_count_24h, 0)
                    AS sender_outgoing_count_24h,

                COALESCE(s.incoming_count_24h, 0)
                    AS sender_incoming_count_24h,

                COALESCE(s.outgoing_count_60m, 0)
                    AS sender_outgoing_count_60m,

                COALESCE(s.incoming_count_60m, 0)
                    AS sender_incoming_count_60m,

                COALESCE(s.incoming_external_count_60m, 0)
                    AS sender_incoming_external_count_60m,

                COALESCE(s.unique_outgoing_counterparties_prior, 0)
                    AS sender_unique_receivers_prior,

                COALESCE(s.unique_incoming_counterparties_prior, 0)
                    AS sender_unique_senders_prior,

                -- Receiver historical activity

                COALESCE(r.incoming_count_24h, 0)
                    AS receiver_incoming_count_24h,

                COALESCE(r.outgoing_count_24h, 0)
                    AS receiver_outgoing_count_24h,

                COALESCE(r.incoming_count_60m, 0)
                    AS receiver_incoming_count_60m,

                COALESCE(r.outgoing_count_60m, 0)
                    AS receiver_outgoing_count_60m,

                COALESCE(r.incoming_external_count_60m, 0)
                    AS receiver_incoming_external_count_60m,

                COALESCE(r.unique_incoming_counterparties_prior, 0)
                    AS receiver_unique_senders_prior,

                COALESCE(r.unique_outgoing_counterparties_prior, 0)
                    AS receiver_unique_receivers_prior,

                -- Relationship features

                CASE
                    WHEN b.from_account_id = b.to_account_id
                    THEN 0

                    WHEN p.first_seen_at < b.timestamp
                    THEN 0

                    ELSE 1
                END AS new_counterparty_flag,

                CASE
                    WHEN COALESCE(
                        s.incoming_external_count_60m,
                        0
                    ) > 0
                    THEN 1 ELSE 0
                END AS sender_recent_inflow_flag

            FROM base b

            LEFT JOIN account_snapshots s

                ON b.from_account_id = s.account_id
               AND b.timestamp = s.timestamp

            LEFT JOIN account_snapshots r

                ON b.to_account_id = r.account_id
               AND b.timestamp = r.timestamp

            LEFT JOIN first_counterparty p

                ON b.from_account_id = p.account_id
               AND b.to_account_id = p.counterparty_id
               AND p.direction = 'out'

            WHERE b.data_split <> 'warmup'

        ) TO '{output_tmp_path}'

        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    # Promote the completed temporary output to the final filename.
    OUTPUT_TMP.replace(OUTPUT)

    # ---------------------------------------------------------
    # 7. Validate output and write a summary report.
    # ---------------------------------------------------------

    print(
        "[7/7] Validating generated features...",
        flush=True
    )

    output_path = str(OUTPUT).replace("'", "''")

    summary = con.execute(f"""
        SELECT
            COUNT(*) AS total_transactions,
            COUNT(DISTINCT transaction_id) AS unique_ids,
            SUM(is_laundering) AS positive_labels,
            MIN(timestamp) AS first_timestamp,
            MAX(timestamp) AS last_timestamp

        FROM read_parquet('{output_path}')
    """).df()

    print("\n===== FEATURE DATASET SUMMARY =====")
    print(summary.to_string(index=False))

    splits = con.execute(f"""
        SELECT
            data_split,
            COUNT(*) AS transactions,
            SUM(is_laundering) AS positives,

            ROUND(
                AVG(is_laundering) * 100,
                5
            ) AS positive_rate_percentage

        FROM read_parquet('{output_path}')

        GROUP BY data_split

        ORDER BY
            CASE data_split
                WHEN 'train' THEN 1
                WHEN 'validation' THEN 2
                WHEN 'test' THEN 3
                ELSE 4
            END
    """).df()

    print("\n===== CHRONOLOGICAL SPLITS =====")
    print(splits.to_string(index=False))

    null_expression = ", ".join(
        f"SUM(CASE WHEN {name} IS NULL THEN 1 ELSE 0 END) AS {name}"
        for name in GRAPH_FEATURES
    )

    nulls = con.execute(f"""
        SELECT {null_expression}
        FROM read_parquet('{output_path}')
    """).df()

    null_count = int(nulls.sum(axis=1).iloc[0])

    unique_check = int(summary.iloc[0]["total_transactions"]) == int(
        summary.iloc[0]["unique_ids"]
    )

    no_warmup = con.execute(f"""
        SELECT COUNT(*)
        FROM read_parquet('{output_path}')
        WHERE data_split = 'warmup'
    """).fetchone()[0] == 0

    if not unique_check:
        raise RuntimeError(
            "Validation failed: duplicate transaction IDs found."
        )

    if not no_warmup:
        raise RuntimeError(
            "Validation failed: warm-up rows found in final output."
        )

    if null_count != 0:
        raise RuntimeError(
            f"Validation failed: {null_count} null graph feature values."
        )

    if set(splits["data_split"]) != {"train", "validation", "test"}:
        raise RuntimeError(
            "Validation failed: unexpected or missing data splits."
        )

    report = {
        "input": str(INPUT),
        "output": str(OUTPUT),
        "total_transactions": int(summary.iloc[0]["total_transactions"]),
        "unique_transaction_ids": int(summary.iloc[0]["unique_ids"]),
        "positive_labels": int(summary.iloc[0]["positive_labels"]),
        "first_timestamp": str(summary.iloc[0]["first_timestamp"]),
        "last_timestamp": str(summary.iloc[0]["last_timestamp"]),
        "splits": splits.to_dict(orient="records"),
        "graph_features": GRAPH_FEATURES,
        "graph_feature_null_count": null_count,
        "checks": {
            "unique_transaction_ids": unique_check,
            "warmup_excluded": no_warmup,
            "no_null_graph_features": null_count == 0,
            "chronological_splits_present": True,
        },
        "point_in_time_rule": (
            "Historical activity windows end one second before "
            "the transaction timestamp. Same-timestamp transactions "
            "are excluded."
        ),
    }

    with open(REPORT, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            default=str
        )

    print("\n===== VALIDATION =====")
    print("Unique transaction IDs:", unique_check)
    print("Warm-up rows excluded:", no_warmup)
    print("Null graph feature values:", null_count)
    print("Chronological splits:", set(splits["data_split"]))

    print("\n===== OUTPUT FILES =====")
    print(OUTPUT)
    print(
        f"Feature file size: {OUTPUT.stat().st_size / 1024**2:.2f} MB"
    )

    print(REPORT)

    print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY.")

finally:
    con.close()

    if OUTPUT_TMP.exists():
        OUTPUT_TMP.unlink()

