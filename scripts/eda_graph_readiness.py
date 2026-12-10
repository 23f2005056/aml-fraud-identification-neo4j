import duckdb

FILE = "data/raw/HI-Small_Trans.csv"

con = duckdb.connect()

con.execute(f"""
    CREATE VIEW transactions AS
    SELECT * FROM read_csv_auto('{FILE}', sample_size=-1)
""")

print("\n===== TOP TRANSACTION HOURS =====")

print(con.execute("""
    SELECT
        date_trunc('hour', Timestamp) AS hour,
        COUNT(*) AS transactions,
        SUM("Is Laundering") AS positives,
        ROUND(AVG("Is Laundering") * 100, 4)
            AS positive_rate
    FROM transactions
    WHERE Timestamp < TIMESTAMP '2022-09-11 00:00:00'
    GROUP BY 1
    ORDER BY transactions DESC
    LIMIT 25
""").df().to_string(index=False))

print("\n===== TRANSACTION TIMESTAMP DISTRIBUTION =====")

print(con.execute("""
    SELECT
        COUNT(DISTINCT Timestamp) AS unique_timestamps,
        MIN(Timestamp) AS earliest,
        MAX(Timestamp) AS latest
    FROM transactions
""").df().to_string(index=False))

print("\n===== DUPLICATE RECORD EXAMPLES =====")

print(con.execute("""
    SELECT
        Timestamp,
        "From Bank",
        Account,
        "To Bank",
        Account_1,
        "Amount Paid",
        "Payment Format",
        "Is Laundering",
        COUNT(*) AS copies
    FROM transactions
    GROUP BY ALL
    HAVING COUNT(*) > 1
    LIMIT 15
""").df().to_string(index=False))

print("\nGRAPH READINESS CHECK COMPLETED")

con.close()
