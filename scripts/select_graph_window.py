import duckdb

FILE = "data/raw/HI-Small_Trans.csv"

con = duckdb.connect()

con.execute(f"""
    CREATE VIEW transactions AS
    SELECT * FROM read_csv_auto('{FILE}', sample_size=-1)
""")

query = """
WITH hourly AS (
    SELECT
        date_trunc('hour', Timestamp) AS hour,
        COUNT(*) AS transaction_count,
        SUM("Is Laundering") AS positive_count
    FROM transactions
    GROUP BY 1
),
candidates AS (
    SELECT
        target.hour AS scoring_hour,
        previous1.transaction_count AS history_hour_1,
        previous2.transaction_count AS history_hour_2,
        target.transaction_count AS scoring_transactions,
        target.positive_count AS scoring_positives,
        previous1.transaction_count
          + previous2.transaction_count
          + target.transaction_count AS total_transactions
    FROM hourly target
    JOIN hourly previous1
      ON previous1.hour = target.hour - INTERVAL '1 hour'
    JOIN hourly previous2
      ON previous2.hour = target.hour - INTERVAL '2 hours'
    WHERE target.hour >= TIMESTAMP '2022-09-03 00:00:00'
      AND target.hour < TIMESTAMP '2022-09-11 00:00:00'
)
SELECT *
FROM candidates
WHERE total_transactions BETWEEN 20000 AND 100000
ORDER BY ABS(total_transactions - 60000)
LIMIT 20
"""

print("\n===== CANDIDATE GRAPH WINDOWS =====")
print(con.execute(query).df().to_string(index=False))

con.close()
