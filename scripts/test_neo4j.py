import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

auth = os.getenv("NEO4J_AUTH")

if not auth or "/" not in auth:
    raise ValueError("NEO4J_AUTH is missing or invalid in .env")

username, password = auth.split("/", 1)

uri = "bolt://localhost:7687"

driver = GraphDatabase.driver(
    uri,
    auth=(username, password)
)

try:
    driver.verify_connectivity()
    print("SUCCESS: Connected to Neo4j!")

    with driver.session(database="neo4j") as session:

        result = session.run("""
            RETURN
                1 AS connection_test,
                datetime() AS server_time
        """)

        print("\nDatabase response:")
        print(result.single().data())

        print("\nExisting constraints:")

        constraints = session.run("""
            SHOW CONSTRAINTS
            YIELD name, type, entityType, labelsOrTypes, properties
            RETURN name, type, entityType, labelsOrTypes, properties
        """)

        for constraint in constraints:
            print(constraint.data())

finally:
    driver.close()
