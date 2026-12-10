import duckdb

FILE = "data/raw/HI-Small_Trans.csv"

con = duckdb.connect()

con.execute(f"""
    CREATE VIEW transactions AS
    SELECT * FROM read_csv_auto('{FILE}', sample_size=-1)
""")

print("\n===== 1. MISSING VALUES ACROSS ALL COLUMNS =====")

print(con.execute("""
    SELECT
        COUNT(*) FILTER (WHERE Timestamp IS NULL) AS missing_timestamp,
        COUNT(*) FILTER (WHERE "From Bank" IS NULL) AS missing_from_bank,
        COUNT(*) FILTER (WHERE Account IS NULL) AS missing_sender,
        COUNT(*) FILTER (WHERE "To Bank" IS NULL) AS missing_to_bank,
        COUNT(*) FILTER (WHERE Account_1 IS NULL) AS missing_receiver,
        COUNT(*) FILTER (WHERE "Amount Received" IS NULL) AS missing_amount_received,
        COUNT(*) FILTER (WHERE "Receiving Currency" IS NULL) AS missing_receiving_currency,
        COUNT(*) FILTER (WHERE "Amount Paid" IS NULL) AS missing_amount_paid,
        COUNT(*) FILTER (WHERE "Payment Currency" IS NULL) AS missing_payment_currency,
        COUNT(*) FILTER (WHERE "Payment Format" IS NULL) AS missing_payment_format,
        COUNT(*) FILTER (WHERE "Is Laundering" IS NULL) AS missing_label
    FROM transactions
""").df().to_string(index=False))


print("\n===== 2. LAUNDERING RATE BY PAYMENT FORMAT =====")

print(con.execute("""
    WITH fmt AS (
        SELECT
            "Payment Format" AS payment_format,
            COUNT(*) AS transactions,
            SUM("Is Laundering") AS positives,
            AVG("Is Laundering") * 100 AS positive_rate
        FROM transactions
        GROUP BY 1
    )
    SELECT
        *,
        ROUND(100.0 * positives /
            NULLIF(SUM(positives) OVER (), 0), 2)
            AS share_of_all_positives
    FROM fmt
    ORDER BY positives DESC
""").df().round(5).to_string(index=False))


print("\n===== 3. SELF-TRANSFER ANALYSIS =====")

print(con.execute("""
    WITH classified AS (
        SELECT
            CASE
                WHEN Account = Account_1
                 AND "From Bank" = "To Bank"
                THEN 'Self-transfer'
                ELSE 'Between accounts'
            END AS transfer_type,
            "Is Laundering"
        FROM transactions
    )
    SELECT
        transfer_type,
        COUNT(*) AS transactions,
        SUM("Is Laundering") AS positives,
        ROUND(AVG("Is Laundering") * 100, 5)
            AS positive_rate
    FROM classified
    GROUP BY transfer_type
""").df().to_string(index=False))


print("\n===== 4. AMOUNT DISTRIBUTION BY PAYMENT CURRENCY =====")

print(con.execute("""
    SELECT
        "Payment Currency" AS currency,
        COUNT(*) AS transactions,
        SUM("Is Laundering") AS positives,
        ROUND(AVG("Is Laundering") * 100, 5)
            AS positive_rate,
        MEDIAN("Amount Paid") AS median_amount,
        QUANTILE_CONT("Amount Paid", 0.95) AS p95_amount,
        QUANTILE_CONT("Amount Paid", 0.99) AS p99_amount,
        MAX("Amount Paid") AS maximum_amount
    FROM transactions
    GROUP BY 1
    ORDER BY transactions DESC
""").df().round(4).to_string(index=False))


print("\n===== 5. DAILY TRANSACTION DISTRIBUTION =====")

print(con.execute("""
    SELECT
        CAST(Timestamp AS DATE) AS transaction_date,
        COUNT(*) AS transactions,
        SUM("Is Laundering") AS positives,
        ROUND(AVG("Is Laundering") * 100, 5)
            AS positive_rate
    FROM transactions
    GROUP BY 1
    ORDER BY 1
""").df().to_string(index=False))


print("\nEDA DEEP DIVE COMPLETED")

con.close()
