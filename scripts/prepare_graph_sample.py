from pathlib import Path
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data/raw/HI-Small_Trans.csv"
OUTPUT_FILE = PROJECT_ROOT / "data/processed/graph_sample.parquet"

START_TIME = "2022-09-07 14:00:00"
SCORING_START = "2022-09-07 16:00:00"
END_TIME = "2022-09-07 17:00:00"

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

# Keep DuckDB memory usage conservative for your WSL environment.
con.execute("SET memory_limit = '768MB'")
con.execute("SET threads = 2")

input_path = str(INPUT_FILE).replace("'", "''")
output_path = str(OUTPUT_FILE).replace("'", "''")

print("Preparing the September 7 transaction window...")

query = f"""
COPY (
    WITH windowed AS (
        SELECT
            CAST(Timestamp AS TIMESTAMP) AS timestamp,
            CAST("From Bank" AS VARCHAR) AS from_bank,
            CAST(Account AS VARCHAR) AS from_account,
            CAST("To Bank" AS VARCHAR) AS to_bank,
            CAST(Account_1 AS VARCHAR) AS to_account,
            CAST("Amount Received" AS DOUBLE) AS amount_received,
            CAST("Receiving Currency" AS VARCHAR) AS receiving_currency,
            CAST("Amount Paid" AS DOUBLE) AS amount_paid,
            CAST("Payment Currency" AS VARCHAR) AS payment_currency,
            CAST("Payment Format" AS VARCHAR) AS payment_format,
            CAST("Is Laundering" AS INTEGER) AS is_laundering

        FROM read_csv_auto('{input_path}', sample_size=-1)

        WHERE Timestamp >= TIMESTAMP '{START_TIME}'
          AND Timestamp < TIMESTAMP '{END_TIME}'
    ),

    hashed AS (
        SELECT *,
            md5(concat_ws('|',
                CAST(timestamp AS VARCHAR),
                from_bank,
                from_account,
                to_bank,
                to_account,
                CAST(amount_received AS VARCHAR),
                receiving_currency,
                CAST(amount_paid AS VARCHAR),
                payment_currency,
                payment_format
            )) AS record_hash

        FROM windowed
    ),

    ranked AS (
        SELECT *,
            ROW_NUMBER() OVER (
                PARTITION BY record_hash
                ORDER BY record_hash
            ) AS duplicate_ordinal

        FROM hashed
    )

    SELECT
        'TX-' || record_hash || '-' ||
            CAST(duplicate_ordinal AS VARCHAR) AS transaction_id,

        timestamp,

        from_bank,
        from_account,
        from_bank || ':' || from_account AS from_account_id,

        to_bank,
        to_account,
        to_bank || ':' || to_account AS to_account_id,

        amount_received,
        receiving_currency,
        amount_paid,
        payment_currency,
        payment_format,

        is_laundering,

        record_hash,
        duplicate_ordinal,

        CASE
            WHEN timestamp < TIMESTAMP '{SCORING_START}'
            THEN 'history'
            ELSE 'scoring'
        END AS data_role

    FROM ranked

) TO '{output_path}'
(FORMAT PARQUET, COMPRESSION ZSTD);
"""

con.execute(query)

print("\n===== PREPARED DATA SUMMARY =====")

summary = con.execute(f"""
    SELECT
        COUNT(*) AS total_transactions,

        COUNT(DISTINCT transaction_id)
            AS unique_transaction_ids,

        COUNT(DISTINCT from_account_id)
            AS unique_sender_accounts,

        COUNT(DISTINCT to_account_id)
            AS unique_receiver_accounts,

        SUM(is_laundering)
            AS total_positive_labels,

        SUM(CASE WHEN data_role = 'history'
            THEN 1 ELSE 0 END)
            AS history_transactions,

        SUM(CASE WHEN data_role = 'scoring'
            THEN 1 ELSE 0 END)
            AS scoring_transactions,

        SUM(CASE WHEN data_role = 'scoring'
            THEN is_laundering ELSE 0 END)
            AS scoring_positive_labels

    FROM read_parquet('{output_path}')
""").df()

print(summary.to_string(index=False))

print("\n===== SAMPLE RECORDS =====")

print(con.execute(f"""
    SELECT *
    FROM read_parquet('{output_path}')
    LIMIT 5
""").df().to_string(index=False))

print("\n===== OUTPUT FILE =====")
print(OUTPUT_FILE)
print(f"File size: {OUTPUT_FILE.stat().st_size / 1024**2:.2f} MB")

print("\nDATA PREPARATION COMPLETED")

con.close()
