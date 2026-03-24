from neo4j import GraphDatabase

from src.config import settings


class Neo4jClient:

    def __init__(self):
        self.driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
        self.driver.verify_connectivity()
        print(f"Connected to Neo4j at {settings.neo4j_uri}")

    def setup_schema(self):
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (t:Technique) REQUIRE t.mitre_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (ta:ThreatActor) REQUIRE ta.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (tac:Tactic) REQUIRE tac.mitre_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (m:Malware) REQUIRE m.mitre_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (tool:Tool) REQUIRE tool.mitre_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (mit:Mitigation) REQUIRE mit.mitre_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Campaign) REQUIRE c.mitre_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (i:Indicator) REQUIRE i.value IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (tgt:Target) REQUIRE tgt.name IS UNIQUE",
        ]
        fulltext_indexes = [
            "CREATE FULLTEXT INDEX technique_fulltext IF NOT EXISTS FOR (t:Technique) ON EACH [t.name, t.description]",
            "CREATE FULLTEXT INDEX actor_fulltext IF NOT EXISTS FOR (ta:ThreatActor) ON EACH [ta.name, ta.aliases_text]",
        ]

        with self.driver.session() as session:
            for stmt in constraints:
                session.run(stmt)
            for stmt in fulltext_indexes:
                try:
                    session.run(stmt)
                except Exception as e:
                    print(f"  Warning (fulltext index): {e}")

        print("Schema initialized successfully")

    def run(self, query: str, params: dict = None) -> list:
        with self.driver.session() as session:
            result = session.run(query, params or {})
            return [record.data() for record in result]

    def batch_run(self, queries: list[tuple[str, dict]]):
        with self.driver.session() as session:
            with session.begin_transaction() as tx:
                for query, params in queries:
                    tx.run(query, params)
                tx.commit()

    def close(self):
        self.driver.close()
