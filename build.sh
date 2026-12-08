#!/usr/bin/env bash
# Build libmusa_commx.so for Moore Threads MTT S5000 (mp_31) with automated ELF symbol audit.
#
# Environment overrides:
#   MUSA_HOME     (default: /usr/local/musa)
#   MCC           (default: mcc)
#   OFFLOAD_ARCH  (default: mp_31)
#   COMMX_OUT_SO  (default: <repo>/commx_musa/libmusa_commx.so)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
MCC="${MCC:-mcc}"
OFFLOAD_ARCH="${OFFLOAD_ARCH:-mp_31}"
BUILD_DIR="${REPO_ROOT}/build"
BUILD_SO="${BUILD_DIR}/libmusa_commx.so"
PKG_SO="${COMMX_OUT_SO:-${REPO_ROOT}/commx_musa/libmusa_commx.so}"

if ! command -v "$MCC" >/dev/null 2>&1; then
  echo "[commx_musa/build] ERROR: compiler '${MCC}' not found in PATH." >&2
  exit 1
fi

mkdir -p "$BUILD_DIR"

echo "[commx_musa/build] Compiling csrc/commx_api.mu -> ${BUILD_SO}"
echo "[commx_musa/build] Compiler: $("$MCC" --version | head -n1)"
echo "[commx_musa/build] Arch: ${OFFLOAD_ARCH} | MUSA_HOME: ${MUSA_HOME}"

"$MCC" -x musa \
  --offload-arch="${OFFLOAD_ARCH}" \
  -std=c++17 \
  -O3 \
  -fmusa-flush-denormals-to-zero \
  -shared -fPIC \
  -I"${REPO_ROOT}/csrc" \
  -I"${MUSA_HOME}/include" \
  -L"${MUSA_HOME}/lib" \
  -Wl,-rpath,"${MUSA_HOME}/lib" \
  "${REPO_ROOT}/csrc/commx_api.mu" \
  -lmccl -lmusa -lpthread \
  -o "${BUILD_SO}"

cp -f "${BUILD_SO}" "${PKG_SO}"

# Automated ELF ABI symbol audit (ensures complete C ABI exported & zero broken symbols)
REQUIRED_SYMBOLS=(
  commx_mccl_alloc
  commx_mccl_free
  commx_last_mccl_alloc
  commx_raw_alloc
  commx_raw_free
  commx_unique_id_size
  commx_get_unique_id
  commx_init
  commx_init_intra_dev_comm
  commx_init_ace_intra
  commx_ace_ce_enabled
  commx_init_gin_dev_comm
  commx_destroy
  commx_abort
  commx_get_async_error
  commx_watchdog_start
  commx_watchdog_arm
  commx_watchdog_touch
  commx_watchdog_stop
  commx_validate_device_ptr
  commx_query_device_caps
  commx_register_buffer
  commx_deregister_buffer
  commx_sym_window_register_only
  commx_sym_window_register_lsa
  commx_sym_window_deregister
  commx_probe_symmetric_window
  commx_enable_all_p2p
  commx_launch_mt2_reducescatter_bf16_accum_v2
  commx_launch_mt2_allgather_fp32_to_bf16_v2
  commx_launch_mt2_allreduce_residual_rmsnorm_v2
  commx_launch_mt2_reducescatter_bf16_accum
  commx_launch_mt2_allgather_fp32_to_bf16
  commx_launch_mt2_allreduce_residual_rmsnorm
  commx_launch_lla2a_alltoall_u64
  commx_launch_gin_barrier
  commx_launch_gin_ring_put
  commx_launch_gin_alltoall
  commx_allgather_bf16
  commx_reducescatter_sum_bf16
  commx_broadcast_bf16
  commx_allreduce_bf16
  commx_allreduce_f32
  commx_allreduce_f64
  commx_alltoall_bf16
  commx_alltoallv_bf16
  commx_ring_p2p_bf16
  commx_launch_fp32_to_bf16_vec
  commx_launch_bf16_add_inplace_vec
  commx_launch_f32_scale_copy_vec
)

if command -v nm >/dev/null 2>&1; then
  EXPORTED="$(nm -D --defined-only "${PKG_SO}")"
  MISSING=0
  for sym in "${REQUIRED_SYMBOLS[@]}"; do
    if ! grep -Eq "[[:space:]]T[[:space:]]+${sym}$" <<< "$EXPORTED"; then
      echo "[commx_musa/build] ERROR: missing exported ABI symbol '${sym}'" >&2
      MISSING=1
    fi
  done
  if (( MISSING != 0 )); then
    exit 1
  fi
  echo "[commx_musa/build] ELF ABI audit PASSED (${#REQUIRED_SYMBOLS[@]} required symbols verified)."
fi

if command -v ldd >/dev/null 2>&1; then
  echo "[commx_musa/build] Linked MCCL/MUSA shared libraries:"
  ldd "${PKG_SO}" | grep -E "mccl|musa" || true
fi

ls -lh "${PKG_SO}"
echo "[commx_musa/build] Build succeeded: ${PKG_SO}"
