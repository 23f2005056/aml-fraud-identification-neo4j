from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/raw/HI-Small_Trans.csv"
OUTPUT = ROOT / "data/processed/ml_transactions.parquet"

TEMP_DIR = Path("/tmp/aml_sentinel_duckdb")
TEMP_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

if not INPUT.exists():
    raise FileNotFoundError(INPUT)

if OUTPUT.exists():
    OUTPUT.unlink()

con = duckdb.connect()

# Conservative settings for WSL's 2.8 GB memory.
con.execute("SET memory_limit = '768MB'")
con.execute("SET threads = 2")
con.execute("SET preserve_insertion_order = false")
con.execute(
    f"SET temp_directory = '{TEMP_DIR.as_posix()}'"
)

input_path = str(INPUT).replace("'", "''")
output_path = str(OUTPUT).replace("'", "''")

print("Preparing chronological ML dataset...")
print("Reading transactions from September 1–10.")

query = f"""
COPY (

    WITH source AS (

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

        FROM read_csv_auto(
            '{input_path}',
            sample_size=-1
        )

        WHERE Timestamp < TIMESTAMP '2022-09-11 00:00:00'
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

        FROM source
    ),

    ranked AS (

        SELECT *,

            ROW_NUMBER() OVER (
                PARTITION BY record_hash
                ORDER BY timestamp
            ) AS duplicate_ordinal

        FROM hashed
    )

    SELECT

        'TX-' || record_hash || '-' ||
        CAST(duplicate_ordinal AS VARCHAR)
            AS transaction_id,

        timestamp,

        from_bank,
        from_account,
        from_bank || ':' || from_account
            AS from_account_id,

        to_bank,
        to_account,
        to_bank || ':' || to_account
            AS to_account_id,

        amount_received,
        receiving_currency,

        amount_paid,
        payment_currency,
        payment_format,

        is_laundering,

        record_hash,
        duplicate_ordinal,

        CASE
            WHEN timestamp < TIMESTAMP '2022-09-02 00:00:00'
                THEN 'warmup'

            WHEN timestamp < TIMESTAMP '2022-09-08 00:00:00'
                THEN 'train'

            WHEN timestamp < TIMESTAMP '2022-09-09 00:00:00'
                THEN 'validation'

            ELSE 'test'
        END AS data_split

    FROM ranked

) TO '{output_path}'
(FORMAT PARQUET, COMPRESSION ZSTD);
"""

con.execute(query)

print("\n===== DATASET SUMMARY =====")

summary = con.execute(f"""
    SELECT
        COUNT(*) AS total_transactions,
        COUNT(DISTINCT transaction_id) AS unique_ids,
        SUM(is_laundering) AS positive_labels
    FROM read_parquet('{output_path}')
""").df()

print(summary.to_string(index=False))

print("\n===== CHRONOLOGICAL SPLITS =====")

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
            WHEN 'warmup' THEN 1
            WHEN 'train' THEN 2
            WHEN 'validation' THEN 3
            WHEN 'test' THEN 4
        END
""").df()

print(splits.to_string(index=False))

if summary.iloc[0]["total_transactions"] != summary.iloc[0]["unique_ids"]:
    raise RuntimeError("Transaction IDs are not unique.")

print("\n===== OUTPUT =====")
print(OUTPUT)
print(
    f"File size: {OUTPUT.stat().st_size / 1024**2:.2f} MB"
)

print("\nML DATASET PREPARATION COMPLETED.")

con.close()
