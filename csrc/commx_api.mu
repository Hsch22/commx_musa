// MUSA-CommX v2.1: Single-TU aggregator entry point for mcc (--offload-arch=mp_31).
// Modular C++/MUSA sources under csrc/runtime/ and csrc/kernels/ are included in one
// translation unit so device kernels inline with zero relocatable device code (RDC) penalty.

#include "runtime/commx_common.h"
#include "runtime/watchdog.mu"
#include "runtime/sym_memory.mu"
#include "runtime/mccl_context.mu"

#include "kernels/mt2_fused.mu"
#include "kernels/ep_gin_lla2a.mu"
#include "kernels/rdma_bucket.mu"
#include "kernels/vec_helpers.mu"
