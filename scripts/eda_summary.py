import duckdb

FILE = "data/raw/HI-Small_Trans.csv"

con = duckdb.connect()

con.execute(f"""
    CREATE VIEW transactions AS
    SELECT * FROM read_csv_auto('{FILE}', sample_size=-1)
""")

print("\n===== BASIC STATISTICS =====")

print(con.execute("""
    SELECT
        COUNT(*) AS total_transactions,
        MIN(Timestamp) AS first_transaction,
        MAX(Timestamp) AS last_transaction,
        COUNT(DISTINCT "From Bank" || ':' || Account)
            AS unique_senders,
        COUNT(DISTINCT "To Bank" || ':' || Account_1)
            AS unique_receivers,
        SUM("Is Laundering") AS laundering_transactions,
        SUM(CASE
            WHEN Account = Account_1
             AND "From Bank" = "To Bank"
            THEN 1 ELSE 0
        END) AS self_transfers
    FROM transactions
""").df().to_string(index=False))

print("\n===== PAYMENT FORMAT =====")

print(con.execute("""
    SELECT
        "Payment Format",
        COUNT(*) AS transactions,
        SUM("Is Laundering") AS laundering,
        ROUND(AVG("Is Laundering") * 100, 5)
            AS laundering_percentage
    FROM transactions
    GROUP BY "Payment Format"
    ORDER BY transactions DESC
""").df().to_string(index=False))

print("\n===== PAYMENT CURRENCIES =====")

print(con.execute("""
    SELECT
        "Payment Currency",
        COUNT(*) AS transactions,
        SUM("Is Laundering") AS laundering
    FROM transactions
    GROUP BY "Payment Currency"
    ORDER BY transactions DESC
    LIMIT 15
""").df().to_string(index=False))

print("\n===== TRANSACTION AMOUNTS =====")

print(con.execute("""
    SELECT
        MIN("Amount Paid") AS minimum,
        MEDIAN("Amount Paid") AS median,
        AVG("Amount Paid") AS average,
        MAX("Amount Paid") AS maximum
    FROM transactions
""").df().to_string(index=False))

print("\n===== MISSING VALUES =====")

print(con.execute("""
    SELECT
        COUNT(*) FILTER (WHERE Timestamp IS NULL) AS missing_timestamp,
        COUNT(*) FILTER (WHERE Account IS NULL) AS missing_sender,
        COUNT(*) FILTER (WHERE Account_1 IS NULL) AS missing_receiver,
        COUNT(*) FILTER (WHERE "Amount Paid" IS NULL) AS missing_amount
    FROM transactions
""").df().to_string(index=False))

print("\nEDA SUMMARY COMPLETED")

con.close()
