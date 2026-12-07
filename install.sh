#!/usr/bin/env bash
# DeepEP-style release build & install into current Python environment.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${REPO_ROOT}/build.sh"
COMMX_SKIP_NATIVE_BUILD=1 python3 -m pip install --no-build-isolation --no-deps "${REPO_ROOT}"
echo "[commx_musa/install] Installed commx_musa successfully."
