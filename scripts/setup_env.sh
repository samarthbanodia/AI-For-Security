#!/usr/bin/env bash
set -e

echo "=== GraphRAG Cybersecurity Pipeline Environment Setup ==="
echo ""

echo "[1/3] Installing Python dependencies..."
pip install -r requirements.txt

echo ""
echo "[2/3] Downloading spaCy language model..."
python -m spacy download en_core_web_lg

echo ""
echo "[3/3] Verifying all imports..."
python - <<'PYEOF'
import sys

checks = [
    ("openai", "openai"),
    ("pinecone", "pinecone"),
    ("neo4j", "neo4j"),
    ("stix2", "stix2"),
    ("mitreattack", "mitreattack"),
    ("ragatouille", "ragatouille"),
    ("FlagEmbedding", "FlagEmbedding"),
    ("spacy", "spacy"),
    ("pydantic", "pydantic"),
    ("typer", "typer"),
    ("rich", "rich"),
    ("pdfminer", "pdfminer"),
    ("bs4", "beautifulsoup4"),
]

all_ok = True
for module, display in checks:
    try:
        __import__(module)
        print(f"  ✓ {display}")
    except ImportError as e:
        print(f"  ✗ {display} — FAILED: {e}")
        all_ok = False

print("")
if all_ok:
    print("All imports successful! Environment is ready.")
    sys.exit(0)
else:
    print("Some imports failed. Check the errors above and re-run pip install -r requirements.txt")
    sys.exit(1)
PYEOF
