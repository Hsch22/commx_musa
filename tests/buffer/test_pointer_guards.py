"""Hardware verification for Layer 1 C-level pointer guards and device capability probing.

Runs on a single MTT S5000 GPU (or multi-GPU node) with MUSA_LAUNCH_BLOCKING=1 and verifies:
  1. commx_query_device_caps() reports MP count (60 on MTT S5000), dmabuf attribute, and SYNC_MEMOPS=0.
  2. commx_validate_device_ptr() rejects:
       - null/zero-size (-3000)
       - CPU tensor and pinned host memory (-3001)
       - cross-device tensor when >=2 GPUs are visible (-3002)
       - out-of-range byte length exceeding allocation (-3003)
       - non-zero sub-slice & expandable_segments pool sub-allocation when zero-offset required (-3004)
  3. commx_validate_device_ptr() accepts valid raw musaMalloc and mcclMemAlloc base allocations (0).
"""
from __future__ import annotations

import ctypes
import os
import sys

import torch
import torch_musa  # noqa: F401

from commx_musa.comm.handle import get_lib


def main() -> int:
    if not torch.musa.is_available():
        print("[test_pointer_guards] SKIP: no MUSA device available")
        return 0

    torch.musa.set_device(0)
    lib = get_lib()

    # 1. Hardware capability probe
    mp_count = ctypes.c_int(-1)
    dmabuf = ctypes.c_int(-1)
    sync_rc = ctypes.c_int(-1)
    rc = int(lib.commx_query_device_caps(0, ctypes.byref(mp_count), ctypes.byref(dmabuf), ctypes.byref(sync_rc)))
    assert rc == 0, f"commx_query_device_caps failed rc={rc}"
    assert mp_count.value > 0, f"unexpected mp_count={mp_count.value}"
    assert dmabuf.value in (0, 1), f"unexpected dmabuf={dmabuf.value}"
    assert sync_rc.value == 0, f"muCtxSetFlags(MU_CTX_SYNC_MEMOPS) failed rc={sync_rc.value}"
    print(f"[test_pointer_guards] caps: mp_count={mp_count.value}, dmabuf={dmabuf.value}, sync_memops_rc={sync_rc.value}")

    # 2. Negative controls: null / CPU / pinned host
    assert int(lib.commx_validate_device_ptr(0, 1024, 0, 0)) == -3000
    cpu_t = torch.empty(1024, dtype=torch.bfloat16, device="cpu")
    assert int(lib.commx_validate_device_ptr(cpu_t.data_ptr(), 2048, 0, 0)) == -3001
    pin_t = torch.empty(1024, dtype=torch.bfloat16, pin_memory=True)
    assert int(lib.commx_validate_device_ptr(pin_t.data_ptr(), 2048, 0, 0)) == -3001

    # 3. Positive + sub-slice / OOB checks on dedicated mcclMemAlloc & musaMalloc allocations
    raw_alloc = torch.musa.MUSAPluggableAllocator(str(lib._name), "commx_raw_alloc", "commx_raw_free")
    mccl_alloc = torch.musa.MUSAPluggableAllocator(str(lib._name), "commx_mccl_alloc", "commx_mccl_free")
    raw_pool = torch.musa.MemPool(raw_alloc.allocator())
    mccl_pool = torch.musa.MemPool(mccl_alloc.allocator())

    with torch.musa.use_mem_pool(raw_pool):
        raw_t = torch.empty(2 * 1024 * 1024, dtype=torch.uint8, device="musa:0")
    with torch.musa.use_mem_pool(mccl_pool):
        mccl_t = torch.empty(2 * 1024 * 1024, dtype=torch.uint8, device="musa:0")

    for name, t in [("raw_musaMalloc", raw_t), ("mcclMemAlloc", mccl_t)]:
        base = int(t.data_ptr())
        nbytes = t.numel()
        assert int(lib.commx_validate_device_ptr(base, nbytes, 0, 0)) == 0, f"{name} base failed"
        assert int(lib.commx_validate_device_ptr(base, nbytes, 1, 0)) == 0, f"{name} zero-offset failed"
        # Sub-slice (+4 KiB) allowed for general register_buffer (0), rejected for symmetric window (-3004)
        assert int(lib.commx_validate_device_ptr(base + 4096, nbytes - 4096, 0, 0)) == 0, f"{name} subslice general failed"
        assert int(lib.commx_validate_device_ptr(base + 4096, nbytes - 4096, 1, 0)) == -3004, f"{name} subslice window must fail"
        # Out-of-bounds length exceeding PyTorch's 20 MiB MemPool slab must fail (-3003)
        assert int(lib.commx_validate_device_ptr(base, nbytes + 64 * 1024 * 1024, 0, 0)) == -3003, f"{name} OOB must fail"

    # 4. PyTorch caching / expandable_segments pool sub-allocation must fail zero-offset check
    t1 = torch.empty(1024 * 1024, dtype=torch.bfloat16, device="musa:0")
    t2 = torch.empty(1024 * 1024, dtype=torch.bfloat16, device="musa:0")
    t_sub = t1[512:]
    assert int(lib.commx_validate_device_ptr(t_sub.data_ptr(), t_sub.numel() * 2, 1, 0)) == -3004
    # Keep t2 live so allocator sub-slice is exercised if expandable_segments is active
    _ = t2.data_ptr()

    # 5. Cross-device check when >= 2 GPUs are visible
    if torch.musa.device_count() >= 2:
        t_dev1 = torch.empty(4096, dtype=torch.bfloat16, device="musa:1")
        assert int(lib.commx_validate_device_ptr(t_dev1.data_ptr(), 8192, 0, 0)) == -3002
        assert int(lib.commx_validate_device_ptr(t_dev1.data_ptr(), 8192, 0, 1)) == 0
        print("[test_pointer_guards] cross-device mismatch guard (-3002) verified on musa:0 vs musa:1")

    print("[test_pointer_guards] ALL POSITIVE & NEGATIVE POINTER GUARD CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
