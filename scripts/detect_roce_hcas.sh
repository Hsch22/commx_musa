#!/usr/bin/env bash
# Dynamically detect active 8x400G compute RoCE HCAs on an MTT S5000 host.
# Filters strictly to compute RoCE subnets (default: 172.[1-9]1.<rail>.<host>/24,
# override via COMMX_MUSA_ROCE_SUBNET_REGEX) so out-of-band storage NICs are excluded.
#
# Usage:
#   bash scripts/detect_roce_hcas.sh [--require-8]
set -euo pipefail

REQUIRE_8=0
if [[ "${1:-}" == "--require-8" ]]; then
  REQUIRE_8=1
fi

OUT="$(python3 - <<'PY'
import os, re, subprocess, sys

try:
    subnet_pat = re.compile(os.environ.get("COMMX_MUSA_ROCE_SUBNET_REGEX", r"\b172\.[1-9]1\.(\d+)\.\d+/"))
    ip_out = subprocess.check_output(["ip", "-4", "-br", "addr"], text=True, stderr=subprocess.DEVNULL)
    roce_rail = {}
    for line in ip_out.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        m = subnet_pat.search(parts[2])
        if m:
            roce_rail[parts[0]] = int(m.group(1))
    ib_out = subprocess.check_output(["ibdev2netdev"], text=True, stderr=subprocess.DEVNULL)
    hcas = []
    for line in ib_out.splitlines():
        m = re.match(r"^(mlx5_\d+)\s+port\s+(\d+)\s+==>\s+(\S+)\s+\(Up\)", line)
        if m and m.group(3) in roce_rail:
            hcas.append((roce_rail[m.group(3)], f"{m.group(1)}:{m.group(2)}"))
    hcas.sort(key=lambda x: x[0])
    print("=" + ",".join(h for _, h in hcas) if hcas else "")
except Exception as e:
    print("", file=sys.stdout)
    sys.exit(0)
PY
)"

if (( REQUIRE_8 == 1 )); then
  CNT=0
  if [[ -n "$OUT" ]]; then
    CNT="$(echo "${OUT#=}" | awk -F',' '{print NF}')"
  fi
  if (( CNT != 8 )); then
    echo "[detect_roce_hcas] ERROR: expected 8 compute RoCE HCAs, got ${CNT} ('${OUT}')" >&2
    exit 1
  fi
fi

echo "$OUT"
