#!/usr/bin/env bash
set -e

MITRE_URL="https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"
OUTPUT_DIR="data/mitre"
OUTPUT_FILE="${OUTPUT_DIR}/enterprise-attack.json"

echo "=== Downloading MITRE ATT&CK STIX Bundle ==="
mkdir -p "${OUTPUT_DIR}"

echo "Source: ${MITRE_URL}"
echo "Destination: ${OUTPUT_FILE}"
echo ""

curl --fail --progress-bar -L "${MITRE_URL}" -o "${OUTPUT_FILE}"

FILE_SIZE=$(du -h "${OUTPUT_FILE}" | cut -f1)
echo ""
echo "Download complete. File size: ${FILE_SIZE}"

echo ""
echo "Computing SHA-256 hash..."
if command -v sha256sum &> /dev/null; then
    HASH=$(sha256sum "${OUTPUT_FILE}" | awk '{print $1}')
elif command -v shasum &> /dev/null; then
    HASH=$(shasum -a 256 "${OUTPUT_FILE}" | awk '{print $1}')
else
    echo "Warning: sha256sum/shasum not found. Skipping hash verification."
    HASH="unavailable"
fi

echo "SHA-256: ${HASH}"
echo "${HASH}  enterprise-attack.json" > "${OUTPUT_FILE}.sha256"
echo "Hash saved to ${OUTPUT_FILE}.sha256"
