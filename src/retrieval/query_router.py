import re


class QueryRouter:

    WEIGHT_PROFILES = {
        "cve_ioc":      {"sparse": 0.70, "dense": 0.15, "graph": 0.15, "use_hyde": False},
        "exact_mitre":  {"sparse": 0.60, "dense": 0.20, "graph": 0.20, "use_hyde": False},
        "semantic":     {"sparse": 0.10, "dense": 0.60, "graph": 0.30, "use_hyde": True},
        "relational":   {"sparse": 0.10, "dense": 0.20, "graph": 0.70, "use_hyde": False},
        "anomaly":      {"sparse": 0.15, "dense": 0.30, "graph": 0.55, "use_hyde": False},
        "attribution":  {"sparse": 0.20, "dense": 0.30, "graph": 0.50, "use_hyde": False},
        "mitigation":   {"sparse": 0.20, "dense": 0.35, "graph": 0.45, "use_hyde": False},
        "default":      {"sparse": 0.25, "dense": 0.40, "graph": 0.35, "use_hyde": False},
    }

    def classify(self, query: str) -> dict:
        q = query.lower()

        # CVE / IP / hash
        if (re.search(r"CVE-\d+", query, re.IGNORECASE)
                or re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", query)
                or re.search(r"\b[0-9a-f]{32,64}\b", q)):
            query_type = "cve_ioc"

        # Exact MITRE technique IDs
        elif re.search(r"\bT\d{4}(?:\.\d{3})?\b", query):
            query_type = "exact_mitre"

        # Semantic similarity
        elif re.search(r"\b(similar|like|related|pattern|find attacks)\b", q):
            query_type = "semantic"

        # Relational / graph traversal
        elif re.search(r"\b(connect|path|after|before|chain|leads to|followed by)\b", q):
            query_type = "relational"

        # Anomaly detection
        elif re.search(r"\b(normal|anomalous|unusual|baseline|expected|suspicious)\b", q):
            query_type = "anomaly"

        # Attribution
        elif re.search(r"\b(who|which group|actor|responsible|behind|attributed)\b", q):
            query_type = "attribution"

        # Mitigation
        elif re.search(r"\b(defend|protect|prevent|counter|mitigate|block)\b", q):
            query_type = "mitigation"

        else:
            query_type = "default"

        profile = self.WEIGHT_PROFILES[query_type].copy()
        profile["query_type"] = query_type
        return profile
