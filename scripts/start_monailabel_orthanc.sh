#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEPLOY_DIR="${REPO_ROOT}/deploy"

echo "[1/2] Starting Orthanc PACS + MONAI Label Docker Compose stack..."
docker compose -f "${DEPLOY_DIR}/docker-compose.yml" up -d

echo "[2/2] Endpoints ready:"
echo "  - Orthanc PACS & OHIF : http://127.0.0.1:8042/ohif"
echo "  - Orthanc DICOMweb    : http://127.0.0.1:8042/dicom-web"
echo "  - MONAI Label Server  : http://127.0.0.1:8000"
echo ""
echo "Alternative local MONAI Label launch (without Docker monailabel container):"
echo "  monailabel start_server --app \"${REPO_ROOT}/monailabel_app\" --studies \"http://127.0.0.1:8042/dicom-web\" --host 0.0.0.0 --port 8000"
