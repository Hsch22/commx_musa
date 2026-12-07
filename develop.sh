#!/usr/bin/env bash
# DeepEP-style in-place developer build: compiles libmusa_commx.so into commx_musa/ and installs editable package.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${REPO_ROOT}/build.sh"

if [[ "${COMMX_SKIP_PIP:-0}" != "1" ]]; then
  COMMX_SKIP_NATIVE_BUILD=1 python3 -m pip install --no-build-isolation --no-deps -e "${REPO_ROOT}"
fi
echo "[commx_musa/develop] Editable development environment ready."
