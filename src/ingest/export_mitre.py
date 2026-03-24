"""
Run with: python -m src.ingest.export_mitre
Parses MITRE ATT&CK STIX bundle and saves structured JSON files to data/processed/
"""
import json
import os
import sys

from src.config import settings
from src.ingest.mitre_parser import MitreStixParser


def main():
    stix_path = settings.mitre_stix_path
    if not os.path.exists(stix_path):
        print(f"ERROR: STIX file not found at {stix_path}")
        print("Run scripts/download_mitre.sh first.")
        sys.exit(1)

    os.makedirs("data/processed", exist_ok=True)

    parser = MitreStixParser(stix_path)
    parsed = parser.parse_all()

    type_map = {
        "tactics": "mitre_tactics",
        "techniques": "mitre_techniques",
        "threat_actors": "mitre_actors",
        "malware": "mitre_malware",
        "tools": "mitre_tools",
        "mitigations": "mitre_mitigations",
        "campaigns": "mitre_campaigns",
        "relationships": "mitre_relationships",
    }

    print("\n=== Saving parsed data to data/processed/ ===")
    for key, filename in type_map.items():
        items = parsed[key]
        output_path = f"data/processed/{filename}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump([item.model_dump() for item in items], f, indent=2, ensure_ascii=False)
        print(f"  Saved {len(items):>5} {key} -> {output_path}")

    print("\n=== Summary ===")
    print(f"  Tactics:       {len(parsed['tactics'])}")
    print(f"  Techniques:    {len(parsed['techniques'])} (includes sub-techniques)")
    print(f"  Threat Actors: {len(parsed['threat_actors'])}")
    print(f"  Malware:       {len(parsed['malware'])}")
    print(f"  Tools:         {len(parsed['tools'])}")
    print(f"  Mitigations:   {len(parsed['mitigations'])}")
    print(f"  Campaigns:     {len(parsed['campaigns'])}")
    print(f"  Relationships: {len(parsed['relationships'])}")

    # Validate expected minimums
    assert len(parsed["techniques"]) > 600, (
        f"Expected > 600 techniques, got {len(parsed['techniques'])}"
    )
    assert len(parsed["relationships"]) > 4000, (
        f"Expected > 4000 relationships, got {len(parsed['relationships'])}"
    )
    print("\n[OK] Validation passed")

    # Spot-check T1566.001
    techniques_by_id = {t.mitre_id: t for t in parsed["techniques"]}
    if "T1566.001" in techniques_by_id:
        t = techniques_by_id["T1566.001"]
        print(f"\nSpot-check T1566.001 ({t.name}):")
        print(f"  Platforms: {t.platforms}")
        print(f"  Tactics:   {t.tactic_ids}")
        assert len(t.tactic_ids) > 0, "T1566.001 should have tactic_ids"
        print("  [OK] Spot-check passed")
    else:
        print("\nWarning: T1566.001 not found in parsed techniques")


if __name__ == "__main__":
    main()
