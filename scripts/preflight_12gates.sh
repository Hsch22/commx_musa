#!/usr/bin/env bash
# MUSA-CommX Layer 0: 12-Gate Hardware, MTLink & RoCE Preflight for Moore Threads MTT S5000 (MP31).
#
# Safety invariant:
#   NEVER reads /sys/kernel/mm/memory_peers/mt_peermem/* (kernel NULL-deref hazard if mt_peermem
#   loaded before mtgpu). Boot order is verified exclusively from dmesg / /var/log/kern.log.
#
# Usage:
#   bash scripts/preflight_12gates.sh --nodes node0,node1 [--allow-busy] [--min-ram-gib 100] [--require-driver 5.2.0]
set -euo pipefail

NODES_CSV=""
ALLOW_BUSY=0
MIN_RAM_GIB=100
CHECK_MOUNT=""
REQUIRE_DRIVER=""
ROCE_SUBNET_REGEX="${COMMX_MUSA_ROCE_SUBNET_REGEX:-\\b172\\.[1-9]1\\.(\\d+)\\.\\d+/}"
SSH_KEY="${COMMX_SSH_KEY:-$HOME/.ssh/id_ed25519}"
SSH_USER="${COMMX_SSH_USER:-$(whoami)}"
SELF_HOST="$(hostname)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --nodes) NODES_CSV="$2"; shift 2 ;;
    --allow-busy) ALLOW_BUSY=1; shift 1 ;;
    --min-ram-gib) MIN_RAM_GIB="$2"; shift 2 ;;
    --check-mount) CHECK_MOUNT="$2"; shift 2 ;;
    --require-driver) REQUIRE_DRIVER="$2"; shift 2 ;;
    --ssh-key) SSH_KEY="$2"; shift 2 ;;
    --ssh-user) SSH_USER="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$NODES_CSV" ]] || { echo "ERROR: --nodes <csv> required" >&2; exit 2; }

run_remote_probe() {
  local host="$1"
  if [[ "$host" == "$SELF_HOST" || "$host" == "localhost" || "$host" == "127.0.0.1" ]]; then
    CHECK_MOUNT="$CHECK_MOUNT" COMMX_MUSA_ROCE_SUBNET_REGEX="$ROCE_SUBNET_REGEX" bash -s
  elif [[ -f "$SSH_KEY" ]]; then
    ssh -i "$SSH_KEY" -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=no \
      "${SSH_USER}@${host}" "CHECK_MOUNT='${CHECK_MOUNT}' COMMX_MUSA_ROCE_SUBNET_REGEX='${ROCE_SUBNET_REGEX}' bash -s"
  else
    ssh -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=no \
      "${SSH_USER}@${host}" "CHECK_MOUNT='${CHECK_MOUNT}' COMMX_MUSA_ROCE_SUBNET_REGEX='${ROCE_SUBNET_REGEX}' bash -s"
  fi
}

IFS="," read -ra NODES <<< "$NODES_CSV"
FAIL=0

for h in "${NODES[@]}"; do
  out="$(run_remote_probe "$h" <<'PROBE_EOF'
set -u
drv=$(cat /proc/driver/musa/version 2>/dev/null | head -n1 | grep -oE "[0-9]+\.[0-9]+\.[0-9]+[^ ]*" | head -n1 || echo UNKNOWN)
l_src=$(cat /sys/module/mtgpu/srcversion 2>/dev/null || echo none)
d_src=$(modinfo -F srcversion mtgpu 2>/dev/null || echo none)
src_ok=$([ -n "$l_src" ] && [ "$l_src" = "$d_src" ] && echo ok || echo mismatch)
# Compatible with both mt_peermem (MUSA 5.2) and mt_peer_mem (alternate/5.3 module name)
pm_mod=$(lsmod | grep -qE "^(mt_peermem|mt_peer_mem) " && echo yes || echo no)
ib_active=$(grep -l ACTIVE /sys/class/infiniband/*/ports/*/state 2>/dev/null | wc -l)

py_info=$(python3 - <<'PY'
import os, re, pathlib, subprocess

# Gate 3: mt_peermem / mt_peer_mem safe boot-order verification
# (NEVER touches /sys/kernel/mm/memory_peers/mt_peermem/*)
try:
    dm = subprocess.check_output(["dmesg"], text=True, stderr=subprocess.DEVNULL, errors="ignore")
except Exception:
    dm = ""
pm_ts, pm_ver, gpu_ts = None, None, None
for ln in dm.splitlines():
    m = re.match(r"^\[\s*([0-9.]+)\]\s*(.*)$", ln)
    if not m:
        continue
    ts, msg = float(m.group(1)), m.group(2)
    if ("mt_peermem" in msg or "mt_peer_mem" in msg) and "insert" in msg:
        pm_ts = ts
        vm = re.search(r"version=([0-9.]+)", msg)
        if vm:
            pm_ver = vm.group(1)
    if "mtgpu" in msg and ("probe" in msg or "init" in msg or "drm" in msg):
        if gpu_ts is None:
            gpu_ts = ts
if pm_ts is None:
    for lf in ("/var/log/kern.log", "/var/log/kern.log.1"):
        p = pathlib.Path(lf)
        if not p.exists():
            continue
        for ln in reversed(p.read_text(errors="ignore").splitlines()):
            if ("mt_peermem" in ln or "mt_peer_mem" in ln) and "insert" in ln:
                tm = re.search(r"\[\s*([0-9.]+)\]", ln)
                vm = re.search(r"version=([0-9.]+)", ln)
                if tm:
                    pm_ts = float(tm.group(1))
                if vm:
                    pm_ver = vm.group(1)
                break
        if pm_ts is not None:
            break

if pm_ts is None:
    pm_order = "unknown"
elif gpu_ts is not None and pm_ts < gpu_ts:
    pm_order = "BROKEN_EARLY(%.1fs<%.1fs)" % (pm_ts, gpu_ts)
elif pm_ts < 60.0:
    pm_order = "BROKEN_EARLY(%.1fs<60s)" % pm_ts
else:
    pm_order = "ok(v=%s,t=%.1fs)" % (pm_ver or "?", pm_ts)

# Gate 5 & 6: Exact 8x400G compute RoCE rails (honors COMMX_MUSA_ROCE_SUBNET_REGEX) + ack_to==0 + rnr==0
subnet_re = re.compile(os.environ.get("COMMX_MUSA_ROCE_SUBNET_REGEX", r"\b172\.[1-9]1\.(\d+)\.\d+/"))
ip_out = subprocess.check_output(["ip", "-4", "-br", "addr"], text=True)
roce_rail = {}
for l in ip_out.splitlines():
    parts = l.split()
    if len(parts) < 3:
        continue
    m = subnet_re.search(parts[2])
    if m:
        roce_rail[parts[0]] = int(m.group(1)) if m.groups() else len(roce_rail)
ib_out = subprocess.check_output(["ibdev2netdev"], text=True)
hcas = []
ack_tot, rnr_tot, bad_rate = 0, 0, 0
for l in ib_out.splitlines():
    m = re.match(r"^(mlx5_\d+)\s+port\s+(\d+)\s+==>\s+(\S+)\s+\(Up\)", l)
    if m and m.group(3) in roce_rail:
        dev, port = m.group(1), m.group(2)
        hcas.append((roce_rail[m.group(3)], "%s:%s" % (dev, port)))
        p_ack = pathlib.Path("/sys/class/infiniband/%s/ports/%s/hw_counters/local_ack_timeout_err" % (dev, port))
        p_rnr = pathlib.Path("/sys/class/infiniband/%s/ports/%s/hw_counters/rnr_nak_retry_err" % (dev, port))
        p_rate = pathlib.Path("/sys/class/infiniband/%s/ports/%s/rate" % (dev, port))
        if p_ack.exists():
            ack_tot += int(p_ack.read_text().strip())
        if p_rnr.exists():
            rnr_tot += int(p_rnr.read_text().strip())
        if p_rate.exists() and "400" not in p_rate.read_text():
            bad_rate += 1
hcas.sort(key=lambda x: x[0])
hca_str = "=" + ",".join(x[1] for x in hcas) if hcas else "NONE"
print("pm_order=%s|rails=%d|ack_to=%d|rnr=%d|bad_rate=%d|hca=%s" % (pm_order, len(hcas), ack_tot, rnr_tot, bad_rate, hca_str))
PY
)

gpu_hwr=0
fw_bad=0
for sf in /proc/driver/musa/gpu0*/status; do
  [ -r "$sf" ] || continue
  c=$(awk "/HWR Event Count/{print \$4}" "$sf" 2>/dev/null || echo 0)
  gpu_hwr=$((gpu_hwr + c))
  grep -q "Driver Status:.*OK" "$sf" || fw_bad=$((fw_bad + 1))
  grep -q "Firmware Status:.*OK" "$sf" || fw_bad=$((fw_bad + 1))
done
dm_hwr=$(dmesg 2>/dev/null | grep -c "reboot fw" || true)
vnt=$(dmesg 2>/dev/null | grep -c "no-vnt" || true)
if [ -n "${CHECK_MOUNT:-}" ]; then
  mnt=$(mountpoint -q "$CHECK_MOUNT" && echo yes || echo no)
else
  mnt="skip"
fi

d1=$(ps -eo pid,stat,comm | awk "\$2 ~ /^D/ && \$3 !~ /^(mtgpu|kworker|kthread|leofs|dmesg|xfs|ext4|jbd2|collector|brw_|systemd|mount)/{print \$1}" | sort -u)
sleep 1
d2=$(ps -eo pid,stat,comm | awk "\$2 ~ /^D/ && \$3 !~ /^(mtgpu|kworker|kthread|leofs|dmesg|xfs|ext4|jbd2|collector|brw_|systemd|mount)/{print \$1}" | sort -u)
d_stuck=$(comm -12 <(printf "%s\n" "$d1") <(printf "%s\n" "$d2") | tr "\n" "," | sed "s/^,//;s/,$//")

busy_cnt=$(mthreads-gmi 2>/dev/null | grep -E "[0-9]+MiB\(" | awk -F"|" "{print \$3}" | awk "{gsub(/MiB.*/,\"\",\$2); if(\$2+0>1024) c++} END{print c+0}")
ram_gib=$(free -g | awk "/Mem:/{print \$7}")

# Gate 12: Verify ActiveLinkBitMask == 0x3fff across ALL local GPUs (not just gpu00)
mtl_tot=0
mtl_ok=0
mtl_bad=""
for cf in /proc/driver/musa/gpu0*/mtlink/capability; do
  [ -r "$cf" ] || continue
  mtl_tot=$((mtl_tot + 1))
  mask=$(awk "/ActiveLinkBitMask/{print \$3}" "$cf" 2>/dev/null || echo none)
  if [ "$mask" = "0x3fff" ]; then
    mtl_ok=$((mtl_ok + 1))
  else
    gname=$(basename "$(dirname "$(dirname "$cf")")")
    mtl_bad="${mtl_bad:+${mtl_bad},}${gname}:${mask}"
  fi
done

echo "drv=${drv}|src=${src_ok}|peer=${pm_mod}|${py_info}|ib=${ib_active}|gpu_hwr=${gpu_hwr}|dm_hwr=${dm_hwr}|fw_bad=${fw_bad}|vnt=${vnt}|mnt=${mnt}|d_stuck=${d_stuck}|busy=${busy_cnt}|ram_gib=${ram_gib}|mtl=${mtl_ok}/${mtl_tot}|mtl_bad=${mtl_bad}"
PROBE_EOF
)"

  echo "[COMMX-12GATE] ${h}: ${out}"

  check_ok=1
  drv_v="$(echo "$out" | sed -n 's/^drv=\([^|]*\)|.*/\1/p')"
  if [[ -n "$REQUIRE_DRIVER" ]]; then
    [[ "$drv_v" == "${REQUIRE_DRIVER}"* ]] || { echo "  FAIL(G1): driver '${drv_v}' != '${REQUIRE_DRIVER}*'" >&2; check_ok=0; }
  else
    # Accept MUSA >= 5.2.0 (covers 5.2.x and 5.3.x)
    python3 - "$drv_v" <<'PY' || { echo "  FAIL(G1): driver '${drv_v}' < 5.2.0" >&2; check_ok=0; }
import re, sys
m = re.match(r"^(\d+)\.(\d+)\.(\d+)", sys.argv[1])
if not m or (int(m.group(1)), int(m.group(2)), int(m.group(3))) < (5, 2, 0):
    sys.exit(1)
PY
  fi
  [[ "$out" == *"|src=ok|"* ]] || { echo "  FAIL(G2): mtgpu srcversion mismatch" >&2; check_ok=0; }
  [[ "$out" == *"|peer=yes|"* && "$out" == *"|pm_order=ok("* ]] || { echo "  FAIL(G3): mt_peermem/mt_peer_mem missing or broken boot order" >&2; check_ok=0; }
  [[ "$out" == *"|ib=11|"* || "$out" == *"|ib=8|"* ]] || { echo "  FAIL(G4): IB active ports unexpected (${out})" >&2; check_ok=0; }
  [[ "$out" == *"|rails=8|"* && "$out" == *"|bad_rate=0|"* ]] || { echo "  FAIL(G5): compute RoCE rails != 8x400G" >&2; check_ok=0; }
  [[ "$out" == *"|ack_to=0|"* && "$out" == *"|rnr=0|"* ]] || { echo "  FAIL(G6): compute-rail ack_to or rnr > 0" >&2; check_ok=0; }
  [[ "$out" == *"|gpu_hwr=0|"* && "$out" == *"|dm_hwr=0|"* && "$out" == *"|fw_bad=0|"* ]] || { echo "  FAIL(G7): GPU HWR or firmware error" >&2; check_ok=0; }
  [[ "$out" == *"|vnt=0|"* ]] || { echo "  FAIL(G8): shared filesystem no-vnt > 0" >&2; check_ok=0; }
  if [[ -n "$CHECK_MOUNT" ]]; then
    [[ "$out" == *"|mnt=yes|"* ]] || { echo "  FAIL(G9): ${CHECK_MOUNT} not mounted" >&2; check_ok=0; }
  fi
  [[ "$out" == *"|d_stuck=|"* ]] || { echo "  FAIL(G10): stuck D-state user processes" >&2; check_ok=0; }
  if (( ALLOW_BUSY == 0 )); then
    [[ "$out" == *"|busy=0|"* ]] || { echo "  FAIL(G11): GPUs busy (>1024 MiB)" >&2; check_ok=0; }
  fi
  ram_v="$(echo "$out" | sed -n 's/.*|ram_gib=\([0-9]*\)|.*/\1/p')"
  if [[ -z "$ram_v" || "$ram_v" -lt "$MIN_RAM_GIB" ]]; then
    echo "  FAIL(G11b): free host RAM ${ram_v:-0} GiB < ${MIN_RAM_GIB} GiB" >&2
    check_ok=0
  fi
  mtl_v="$(echo "$out" | sed -n 's/.*|mtl=\([0-9]*\/[0-9]*\)|.*/\1/p')"
  mtl_ok_v="${mtl_v%/*}"
  mtl_tot_v="${mtl_v#*/}"
  if [[ -z "$mtl_tot_v" || "$mtl_tot_v" -eq 0 || "$mtl_ok_v" -ne "$mtl_tot_v" ]]; then
    echo "  FAIL(G12): MTLink ActiveLinkBitMask != 0x3fff across all GPUs (${mtl_v:-none}, ${out##*mtl_bad=})" >&2
    check_ok=0
  fi

  if (( check_ok == 0 )); then
    FAIL=1
  fi
done

if (( FAIL != 0 )); then
  echo "[COMMX-12GATE] FAILED: one or more nodes violated hardware/RDMA gates." >&2
  exit 1
fi
echo "[COMMX-12GATE] ALL 12 GATES PASSED across ${#NODES[@]} node(s)."
