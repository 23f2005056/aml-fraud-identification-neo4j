import duckdb

FILE = "data/raw/HI-Small_Trans.csv"

con = duckdb.connect()

con.execute(f"""
    CREATE VIEW transactions AS
    SELECT * FROM read_csv_auto('{FILE}', sample_size=-1)
""")

print("\n===== EXACT DUPLICATE CHECK =====")

print(con.execute("""
    WITH duplicate_groups AS (
        SELECT COUNT(*) AS n
        FROM transactions
        GROUP BY
            Timestamp,
            "From Bank",
            Account,
            "To Bank",
            Account_1,
            "Amount Received",
            "Receiving Currency",
            "Amount Paid",
            "Payment Currency",
            "Payment Format",
            "Is Laundering"
        HAVING COUNT(*) > 1
    )
    SELECT
        COUNT(*) AS duplicate_groups,
        COALESCE(SUM(n - 1), 0) AS excess_duplicate_rows
    FROM duplicate_groups
""").df().to_string(index=False))

print("\n===== INVALID VALUES =====")

print(con.execute("""
    SELECT
        COUNT(*) FILTER (WHERE "Amount Paid" <= 0)
            AS nonpositive_paid_amount,
        COUNT(*) FILTER (WHERE "Amount Received" <= 0)
            AS nonpositive_received_amount,
        COUNT(*) FILTER (WHERE "Is Laundering" NOT IN (0,1))
            AS invalid_labels
    FROM transactions
""").df().to_string(index=False))

print("\n===== TOTAL UNIQUE ACCOUNTS =====")

print(con.execute("""
    SELECT COUNT(*) AS unique_accounts
    FROM (
        SELECT "From Bank" AS bank, Account AS account
        FROM transactions

        UNION

        SELECT "To Bank" AS bank, Account_1 AS account
        FROM transactions
    ) accounts
""").df().to_string(index=False))

print("\nINTEGRITY CHECK COMPLETED")

con.close()
