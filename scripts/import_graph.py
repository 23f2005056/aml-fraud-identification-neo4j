import argparse
import os
from pathlib import Path

import duckdb
from dotenv import load_dotenv
from neo4j import GraphDatabase


ROOT = Path(__file__).resolve().parents[1]
PARQUET_FILE = ROOT / "data/processed/graph_sample.parquet"

load_dotenv(ROOT / ".env")

auth = os.getenv("NEO4J_AUTH")
if not auth or "/" not in auth:
    raise RuntimeError("NEO4J_AUTH is missing or invalid in .env")

username, password = auth.split("/", 1)
URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")


IMPORT_QUERY = """
UNWIND $rows AS row

MERGE (sender:Account {account_id: row.from_account_id})
SET sender.bank_id = row.from_bank,
    sender.account_number = row.from_account

MERGE (receiver:Account {account_id: row.to_account_id})
SET receiver.bank_id = row.to_bank,
    receiver.account_number = row.to_account

MERGE (t:Transaction {transaction_id: row.transaction_id})
SET
    t.timestamp = localdatetime(row.timestamp),
    t.amount_paid = row.amount_paid,
    t.payment_currency = row.payment_currency,
    t.amount_received = row.amount_received,
    t.receiving_currency = row.receiving_currency,
    t.payment_format = row.payment_format,
    t.data_role = row.data_role,
    t.record_hash = row.record_hash,
    t.duplicate_ordinal = row.duplicate_ordinal,
    t.is_self_transfer =
        row.from_account_id = row.to_account_id

MERGE (sender)-[:SENT]->(t)
MERGE (t)-[:RECEIVED_BY]->(receiver)

RETURN count(t) AS processed
"""


def import_batch(tx, rows):
    result = tx.run(IMPORT_QUERY, rows=rows)
    record = result.single()

    if record is None:
        raise RuntimeError("Neo4j returned no batch result.")

    processed = record["processed"]
    summary = result.consume()

    return {
        "processed": processed,
        "nodes_created": summary.counters.nodes_created,
        "relationships_created": summary.counters.relationships_created,
    }


def get_graph_counts(session):
    account_count = session.run(
        "MATCH (a:Account) RETURN count(a) AS n"
    ).single()["n"]

    transaction_count = session.run(
        "MATCH (t:Transaction) RETURN count(t) AS n"
    ).single()["n"]

    sent_count = session.run(
        "MATCH ()-[r:SENT]->() RETURN count(r) AS n"
    ).single()["n"]

    received_count = session.run(
        "MATCH ()-[r:RECEIVED_BY]->() RETURN count(r) AS n"
    ).single()["n"]

    return {
        "accounts": account_count,
        "transactions": transaction_count,
        "sent_relationships": sent_count,
        "received_relationships": received_count,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Import AML transactions into Neo4j."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Number of transactions to import. Use 0 for all.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Transactions per Neo4j write transaction.",
    )

    args = parser.parse_args()

    if args.limit < 0 or args.batch_size <= 0:
        parser.error("Limit must be >= 0 and batch size must be > 0.")

    if not PARQUET_FILE.exists():
        raise FileNotFoundError(PARQUET_FILE)

    parquet_path = str(PARQUET_FILE).replace("'", "''")

    con = duckdb.connect()
    con.execute("SET memory_limit = '768MB'")
    con.execute("SET threads = 2")

    total_available = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{parquet_path}')"
    ).fetchone()[0]

    expected = (
        total_available
        if args.limit == 0
        else min(args.limit, total_available)
    )

    query = f"""
        SELECT
            transaction_id,
            CAST(timestamp AS VARCHAR) AS timestamp,
            from_bank,
            from_account,
            from_account_id,
            to_bank,
            to_account,
            to_account_id,
            amount_paid,
            payment_currency,
            amount_received,
            receiving_currency,
            payment_format,
            data_role,
            record_hash,
            duplicate_ordinal

        FROM read_parquet('{parquet_path}')
        ORDER BY timestamp, transaction_id
    """

    if args.limit > 0:
        query += f" LIMIT {args.limit}"

    cursor = con.execute(query)
    columns = [description[0] for description in cursor.description]

    print("\n===== AML SENTINEL GRAPH IMPORT =====")
    print(f"Available transactions: {total_available:,}")
    print(f"Transactions to import: {expected:,}")
    print(f"Batch size: {args.batch_size}")

    driver = GraphDatabase.driver(
        URI,
        auth=(username, password),
        max_connection_pool_size=5,
    )

    total_processed = 0

    try:
        driver.verify_connectivity()
        print("\nNeo4j connection successful.")

        with driver.session(database=DATABASE) as session:

            batch_number = 0

            while True:
                raw_batch = cursor.fetchmany(args.batch_size)

                if not raw_batch:
                    break

                rows = []

                for values in raw_batch:
                    row = dict(zip(columns, values))

                    # Convert timestamp into ISO-style local datetime.
                    row["timestamp"] = str(
                        row["timestamp"]
                    ).replace(" ", "T", 1)

                    row["duplicate_ordinal"] = int(
                        row["duplicate_ordinal"]
                    )

                    rows.append(row)

                result = session.execute_write(
                    import_batch,
                    rows,
                )

                batch_number += 1
                total_processed += result["processed"]

                print(
                    f"Batch {batch_number}: "
                    f"{result['processed']} transactions processed | "
                    f"{result['nodes_created']} nodes created | "
                    f"{result['relationships_created']} relationships created"
                )

        with driver.session(database=DATABASE) as session:
            counts = get_graph_counts(session)

        print("\n===== FINAL GRAPH COUNTS =====")

        for name, count in counts.items():
            print(f"{name}: {count:,}")

        print("\n===== IMPORT SUMMARY =====")
        print(f"Rows processed: {total_processed:,}")
        print(f"Expected rows: {expected:,}")

        if total_processed != expected:
            raise RuntimeError("Imported row count does not match expected count.")

        if counts["transactions"] != counts["sent_relationships"]:
            raise RuntimeError("SENT relationship count mismatch.")

        if counts["transactions"] != counts["received_relationships"]:
            raise RuntimeError("RECEIVED_BY relationship count mismatch.")

        print("\nIMPORT COMPLETED AND BASIC CHECKS PASSED.")

    finally:
        driver.close()
        con.close()


if __name__ == "__main__":
    main()
