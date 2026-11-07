#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Use repo root on PYTHONPATH so defection_agents does not shadow stdlib `secrets`.
export PYTHONPATH="${REPO_ROOT}/annotation:${REPO_ROOT}"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate agentic-defection

cd "${REPO_ROOT}"
python -m unittest discover -s annotation/tests -v "$@"
