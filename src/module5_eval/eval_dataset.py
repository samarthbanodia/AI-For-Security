"""
Module 5 - Evaluation Dataset
================================
Hardcoded evaluation queries with ground-truth answers.

Three tiers:
  FACTUAL   - Direct lookups (technique IDs, actor names, CVE numbers)
  REASONING - Multi-hop reasoning (attack chains, attribution, defense mapping)
  ANALYTICAL - Complex analysis (threat profiling, campaign reconstruction, prediction)

Each query has:
  - query: the natural language question
  - tier: FACTUAL | REASONING | ANALYTICAL
  - ground_truth_techniques: list of expected MITRE technique IDs in the answer
  - ground_truth_actors: list of expected actor names
  - expected_keywords: keywords that should appear in a good answer
  - negative_keywords: keywords that should NOT appear (hallucinations)
  - notes: analyst context
"""

EVAL_QUERIES = [
    # ── FACTUAL tier ──────────────────────────────────────────────────────────
    {
        "query_id": "F01",
        "query": "What MITRE ATT&CK techniques does APT36 (Transparent Tribe) use?",
        "tier": "FACTUAL",
        "ground_truth_techniques": ["T1566", "T1059", "T1105", "T1027", "T1071"],
        "ground_truth_actors": ["APT36", "Transparent Tribe"],
        "expected_keywords": ["spear phishing", "command and control", "C2", "Pakistan"],
        "negative_keywords": [],
        "notes": "APT36 is a Pakistan-attributed APT targeting Indian government/military",
    },
    {
        "query_id": "F02",
        "query": "What is MITRE technique T1059.001 and which actors use it?",
        "tier": "FACTUAL",
        "ground_truth_techniques": ["T1059.001"],
        "ground_truth_actors": [],
        "expected_keywords": ["PowerShell", "scripting", "command interpreter"],
        "negative_keywords": [],
        "notes": "PowerShell sub-technique",
    },
    {
        "query_id": "F03",
        "query": "What mitigations exist for credential dumping techniques?",
        "tier": "FACTUAL",
        "ground_truth_techniques": ["T1003"],
        "ground_truth_actors": [],
        "expected_keywords": ["credential", "LSASS", "mimikatz", "privileged account management"],
        "negative_keywords": [],
        "notes": "T1003 OS Credential Dumping",
    },
    {
        "query_id": "F04",
        "query": "List all tactics in MITRE ATT&CK Enterprise framework.",
        "tier": "FACTUAL",
        "ground_truth_techniques": [],
        "ground_truth_actors": [],
        "expected_keywords": [
            "Initial Access", "Execution", "Persistence", "Privilege Escalation",
            "Defense Evasion", "Credential Access", "Discovery", "Lateral Movement",
            "Collection", "Command and Control", "Exfiltration", "Impact",
        ],
        "negative_keywords": [],
        "notes": "Should enumerate all 14 tactics",
    },
    {
        "query_id": "F05",
        "query": "What malware is associated with SideCopy APT group?",
        "tier": "FACTUAL",
        "ground_truth_techniques": [],
        "ground_truth_actors": ["SideCopy"],
        "expected_keywords": ["SideCopy", "malware", "Pakistan"],
        "negative_keywords": [],
        "notes": "SideCopy APT group",
    },

    # ── REASONING tier ────────────────────────────────────────────────────────
    {
        "query_id": "R01",
        "query": "What is the complete attack chain used in the Pahalgam advisory? List techniques in order.",
        "tier": "REASONING",
        "ground_truth_techniques": ["T1566", "T1059", "T1027", "T1071", "T1041"],
        "ground_truth_actors": ["APT36", "Pakistan Cyber Force"],
        "expected_keywords": ["initial access", "phishing", "execution", "exfiltration", "India"],
        "negative_keywords": [],
        "notes": "Multi-hop attack chain reasoning from report graph",
    },
    {
        "query_id": "R02",
        "query": "Which threat actors target Indian government infrastructure and what techniques do they share?",
        "tier": "REASONING",
        "ground_truth_techniques": ["T1566", "T1059", "T1071"],
        "ground_truth_actors": ["APT36", "SideCopy", "Transparent Tribe"],
        "expected_keywords": ["government", "India", "spear phishing", "C2"],
        "negative_keywords": [],
        "notes": "Cross-actor comparison requiring graph traversal",
    },
    {
        "query_id": "R03",
        "query": "What CVEs were exploited in the Pahalgam attack campaign and which MITRE techniques do they map to?",
        "tier": "REASONING",
        "ground_truth_techniques": ["T1190", "T1203"],
        "ground_truth_actors": [],
        "expected_keywords": ["CVE", "exploit", "vulnerability", "technique"],
        "negative_keywords": [],
        "notes": "CVE → Technique cross-graph traversal",
    },
    {
        "query_id": "R04",
        "query": "How should a SOC team prioritize defenses against the techniques used by Pakistan-attributed APT groups?",
        "tier": "REASONING",
        "ground_truth_techniques": ["T1566", "T1059", "T1071", "T1027"],
        "ground_truth_actors": ["APT36", "SideCopy"],
        "expected_keywords": ["mitigation", "defense", "detection", "monitoring", "email"],
        "negative_keywords": [],
        "notes": "Defensive reasoning requiring actor→technique→mitigation path",
    },
    {
        "query_id": "R05",
        "query": "What data sources should be monitored to detect APT36 activity?",
        "tier": "REASONING",
        "ground_truth_techniques": ["T1566", "T1059", "T1071"],
        "ground_truth_actors": ["APT36"],
        "expected_keywords": ["data source", "logs", "network", "process", "monitoring"],
        "negative_keywords": [],
        "notes": "Technique → DataSource mapping",
    },

    # ── ANALYTICAL tier ───────────────────────────────────────────────────────
    {
        "query_id": "A01",
        "query": "Provide a comprehensive threat profile for the Pahalgam cyber attack: attribution, TTPs, targets, and indicators.",
        "tier": "ANALYTICAL",
        "ground_truth_techniques": ["T1566", "T1059", "T1027", "T1071", "T1041", "T1082"],
        "ground_truth_actors": ["APT36", "Pakistan"],
        "expected_keywords": [
            "attribution", "Pakistan", "India", "government", "military",
            "spear phishing", "malware", "C2", "indicator",
        ],
        "negative_keywords": [],
        "notes": "Full threat intelligence report generation",
    },
    {
        "query_id": "A02",
        "query": "Compare the attack techniques of APT36 versus a Chinese APT group like APT41. What are the key differences?",
        "tier": "ANALYTICAL",
        "ground_truth_techniques": ["T1566", "T1059", "T1071"],
        "ground_truth_actors": ["APT36", "APT41"],
        "expected_keywords": ["APT36", "APT41", "Pakistan", "China", "technique", "difference"],
        "negative_keywords": [],
        "notes": "Cross-actor analytical comparison",
    },
    {
        "query_id": "A03",
        "query": "What is the likely next phase of the Pahalgam attack campaign based on the observed TTPs and MITRE ATT&CK framework?",
        "tier": "ANALYTICAL",
        "ground_truth_techniques": ["T1486", "T1048", "T1041", "T1070"],
        "ground_truth_actors": [],
        "expected_keywords": ["lateral movement", "exfiltration", "persistence", "next phase"],
        "negative_keywords": [],
        "notes": "Predictive analysis based on kill chain",
    },
    {
        "query_id": "A04",
        "query": "Which MITRE ATT&CK sub-techniques under T1059 (Command and Scripting Interpreter) are most commonly used by nation-state APT groups?",
        "tier": "ANALYTICAL",
        "ground_truth_techniques": ["T1059.001", "T1059.003", "T1059.005", "T1059.006"],
        "ground_truth_actors": [],
        "expected_keywords": ["PowerShell", "Windows Command Shell", "Python", "sub-technique"],
        "negative_keywords": [],
        "notes": "Sub-technique aggregation analysis",
    },
    {
        "query_id": "A05",
        "query": "Analyze the relationship between website defacement campaigns and Pakistani hacktivist groups. What techniques and targets are involved?",
        "tier": "ANALYTICAL",
        "ground_truth_techniques": ["T1498", "T1499", "T1190"],
        "ground_truth_actors": ["Pakistan Cyber Force", "Team Insane PK"],
        "expected_keywords": ["defacement", "hacktivist", "Pakistan", "website", "target"],
        "negative_keywords": [],
        "notes": "Hacktivist group analysis from report data",
    },
]


def get_queries_by_tier(tier: str) -> list[dict]:
    return [q for q in EVAL_QUERIES if q["tier"] == tier]


def get_query_by_id(query_id: str) -> dict | None:
    for q in EVAL_QUERIES:
        if q["query_id"] == query_id:
            return q
    return None
