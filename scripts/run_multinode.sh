#!/usr/bin/env bash
# Standalone Multi-Node MTT S5000 Docker + torchrun launcher for commx_musa.
#
# Resolves MCCL_IB_HCA independently on EACH node via scripts/detect_roce_hcas.sh so
# heterogeneous PCIe/mlx5 numbering across hosts (e.g., mlx5_0,1,4..8,11 vs mlx5_0..6,9)
# always binds exclusively to each node's 8x400G compute RoCE rails (172.[1-9]1.*).
#
# Usage:
#   bash scripts/run_multinode.sh \
#     --nodes node0,node1 \
#     --image <your-musa-5.2-pytorch-image> \
#     --master-port 29621 \
#     -- scripts/bench_commx.py --out-json benchmarks/bench_16gpu_2node.json
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NODES_CSV=""
IMAGE="${COMMX_MUSA_IMAGE:-}"
GPU_PASSTHROUGH="${COMMX_GPU_PASSTHROUGH:-mtgpu}"
MASTER_PORT="${COMMX_MASTER_PORT:-29621}"
NPROC_PER_NODE="${COMMX_NPROC_PER_NODE:-8}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
SOCK_IF="${COMMX_SOCKET_IFNAME:-bond0}"
IB_GID="${COMMX_IB_GID_INDEX:-3}"
MOUNT_ROOT="${COMMX_MOUNT_ROOT:-$REPO_ROOT}"
JOB_TAG="${COMMX_JOB_TAG:-commx_run_$$}"
SSH_KEY="${COMMX_SSH_KEY:-$HOME/.ssh/id_ed25519}"
SSH_USER="${COMMX_SSH_USER:-$(whoami)}"
SELF_HOST="$(hostname)"

CMD_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --nodes) NODES_CSV="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --gpu-passthrough) GPU_PASSTHROUGH="$2"; shift 2 ;;
    --master-port) MASTER_PORT="$2"; shift 2 ;;
    --nproc-per-node) NPROC_PER_NODE="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --sock-if) SOCK_IF="$2"; shift 2 ;;
    --mount) MOUNT_ROOT="$2"; shift 2 ;;
    --tag) JOB_TAG="$2"; shift 2 ;;
    --ssh-key) SSH_KEY="$2"; shift 2 ;;
    --ssh-user) SSH_USER="$2"; shift 2 ;;
    --) shift; CMD_ARGS=("$@"); break ;;
    *) echo "Unknown arg: $1 (pass python script + args after '--')" >&2; exit 2 ;;
  esac
done

[[ -n "$NODES_CSV" ]] || { echo "ERROR: --nodes <csv> required" >&2; exit 2; }
[[ -n "$IMAGE" ]] || { echo "ERROR: --image <docker-image> or COMMX_MUSA_IMAGE env required" >&2; exit 2; }
[[ ${#CMD_ARGS[@]} -gt 0 ]] || { echo "ERROR: command after '--' required" >&2; exit 2; }

IFS="," read -ra NODES <<< "$NODES_CSV"
NNODES="${#NODES[@]}"
MASTER_HOST="${NODES[0]}"

run_ssh() {
  local host="$1"; shift
  if [[ "$host" == "$SELF_HOST" || "$host" == "localhost" ]]; then
    bash -lc "$*"
  elif [[ -f "$SSH_KEY" ]]; then
    ssh -n -i "$SSH_KEY" -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no \
      "${SSH_USER}@${host}" "bash -lc $(printf '%q' "$*")"
  else
    ssh -n -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no \
      "${SSH_USER}@${host}" "bash -lc $(printf '%q' "$*")"
  fi
}

MASTER_ADDR="$(run_ssh "$MASTER_HOST" "ip -4 -o addr show dev ${SOCK_IF} 2>/dev/null | awk '{split(\$4,a,\"/\"); print a[1]; exit}' || hostname -I | awk '{print \$1}'")"
echo "[run_multinode] nodes=${NODES_CSV} (nnodes=${NNODES}, nproc=${NPROC_PER_NODE}, passthrough=${GPU_PASSTHROUGH}) master=${MASTER_ADDR}:${MASTER_PORT}"

QUOTED_CMD="$(printf '%q ' "${CMD_ARGS[@]}")"
PIDS=()
RC_FILES=()
TMP_RC_DIR="$(mktemp -d /tmp/commx_launch_XXXXXX)"
trap 'rm -rf "$TMP_RC_DIR"' EXIT

for idx in "${!NODES[@]}"; do
  host="${NODES[$idx]}"
  cname="${JOB_TAG}_n${idx}"
  rc_file="${TMP_RC_DIR}/rc_${idx}"
  RC_FILES+=("$rc_file")

  REMOTE_CMD=$(cat <<EOF
set -euo pipefail
IB_HCA="\$(bash ${REPO_ROOT}/scripts/detect_roce_hcas.sh --require-8)"
echo "[run_multinode][node${idx}:${host}] MCCL_IB_HCA=\${IB_HCA}"

DEV_ARGS=()
IFS="," read -ra GPU_ARR <<< "${GPUS}"
if [[ "${GPU_PASSTHROUGH}" == "mtgpu" ]]; then
  for g in "\${GPU_ARR[@]}"; do
    DEV_ARGS+=(--device "/dev/mtgpu.\${g}")
  done
  DEV_ARGS+=(-v /dev/dri:/dev/dri -e "MUSA_VISIBLE_DEVICES=${GPUS}")
  for _lib in /etc/musa.ini /usr/lib/libmtml.so /usr/lib/libmtml.so.1 \
              /usr/lib/x86_64-linux-gnu/libmusa.so \
              /usr/lib/x86_64-linux-gnu/libmusa.so.1 \
              /usr/lib/x86_64-linux-gnu/libmusa.so.5.2.0 \
              /usr/lib/x86_64-linux-gnu/libmusadebugger.so \
              /usr/lib/x86_64-linux-gnu/libmusa_dri_support.so.1.0.0; do
    if [[ -e "\$_lib" ]]; then
      DEV_ARGS+=(-v "\${_lib}:\${_lib}:ro")
    fi
  done
elif [[ "${GPU_PASSTHROUGH}" == "cdi" ]]; then
  for g in "\${GPU_ARR[@]}"; do
    DEV_ARGS+=(--device "mthreads.com/gpu=gpu\${g}")
  done
elif [[ "${GPU_PASSTHROUGH}" == "mthreads" ]]; then
  DEV_ARGS+=(--runtime=mthreads -e "MTHREADS_VISIBLE_DEVICES=${GPUS}" -e "MTHREADS_DRIVER_CAPABILITIES=compute,utility")
else
  echo "Unsupported --gpu-passthrough=${GPU_PASSTHROUGH} (expected mtgpu, cdi, or mthreads)" >&2
  exit 1
fi

docker rm -f "${cname}" >/dev/null 2>&1 || true
docker run --rm --pull=never --name "${cname}" \
  "\${DEV_ARGS[@]}" \
  --network=host --ipc=host --cap-add=IPC_LOCK --device /dev/infiniband \
  -v /sys:/sys:ro -v "${MOUNT_ROOT}:${MOUNT_ROOT}" \
  --shm-size=64g --ulimit memlock=-1 \
  -w "${REPO_ROOT}" \
  -e PYTHONPATH="${REPO_ROOT}" \
  -e GLOO_SOCKET_IFNAME="${SOCK_IF}" \
  -e MCCL_SOCKET_IFNAME="${SOCK_IF}" \
  -e MCCL_NET=IB \
  -e MCCL_IB_DISABLE=0 \
  -e MCCL_IB_HCA="\${IB_HCA}" \
  -e MCCL_IB_GID_INDEX="${IB_GID}" \
  -e MCCL_IB_TC=106 \
  -e MCCL_IB_TIMEOUT=22 \
  -e MCCL_IB_RETRY_CNT=7 \
  -e MCCL_IB_QPS_PER_CONNECTION=4 \
  -e MCCL_IB_SPLIT_DATA_ON_QPS=1 \
  -e MCCL_IB_PCI_RELAXED_ORDERING=1 \
  -e MCCL_PROTO=Simple \
  -e MCCL_ALGO=Ring \
  -e MCCL_LOCAL_REGISTER=0 \
  -e MCCL_NET_GDR_READ=1 \
  -e MCCL_BUFFSIZE=33554432 \
  -e MCCL_NET_SHARED_BUFFERS=0 \
  -e MCCL_CHECK_POINTERS=0 \
  -e MCCL_DEBUG="${MCCL_DEBUG:-WARN}" \
  -e TORCH_MCCL_ASYNC_ERROR_HANDLING=1 \
  -e TORCH_MCCL_BLOCKING_WAIT=0 \
  -e MUSA_USERQ="${MUSA_USERQ:-1}" \
  -e MUSA_DEVICE_MAX_CONNECTIONS="${MUSA_DEVICE_MAX_CONNECTIONS:-8}" \
  -e MUSA_BLOCK_SCHEDULE_MODE=1 \
  -e MUSA_EXECUTION_TIMEOUT=3200000 \
  -e PYTORCH_MUSA_ALLOC_CONF="expandable_segments:True" \
  -e PYTHONFAULTHANDLER=1 \
  -e MKL_NUM_THREADS=1 \
  -e OMP_NUM_THREADS=4 \
  "${IMAGE}" \
  bash -lc '
    if [[ ! -e /usr/lib/x86_64-linux-gnu/libmlx5.so && -e /usr/lib/x86_64-linux-gnu/libmlx5.so.1 ]]; then
      ln -sf /usr/lib/x86_64-linux-gnu/libmlx5.so.1 /usr/lib/x86_64-linux-gnu/libmlx5.so 2>/dev/null || true
      ldconfig 2>/dev/null || true
    fi
    exec torchrun \
      --nnodes="'"${NNODES}"'" \
      --nproc_per_node="'"${NPROC_PER_NODE}"'" \
      --node_rank="'"${idx}"'" \
      --master_addr="'"${MASTER_ADDR}"'" \
      --master_port="'"${MASTER_PORT}"'" \
      '"${QUOTED_CMD}"'
  '
EOF
)

  (
    set +e
    run_ssh "$host" "$REMOTE_CMD"
    echo $? > "$rc_file"
  ) &
  PIDS+=($!)
done

OVERALL_RC=0
for idx in "${!PIDS[@]}"; do
  wait "${PIDS[$idx]}" || true
  rc="$(cat "${RC_FILES[$idx]}" 2>/dev/null || echo 1)"
  echo "[run_multinode] node${idx} (${NODES[$idx]}) exited with rc=${rc}"
  if (( rc != 0 && OVERALL_RC == 0 )); then
    OVERALL_RC="$rc"
  fi
done

exit "$OVERALL_RC"
