"""Layer 1 unit test: SymMemPool, 2 MiB SymArena alignment, symmetric window probe, and HBM budget planner."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commx_musa import (
    DOMAIN_INTRA,
    DOMAIN_WORLD,
    CommXContext,
    MusaCommX,
    check_mccl_so,
    plan_hbm_budget,
)
from utils import cleanup_dist, init_dist


def main() -> None:
    rank, world, local_rank, local_world, dev, _ = init_dist()

    # 1. Library ABI consistency audit
    so_audit = check_mccl_so(strict=False)
    assert len(so_audit["mapped_mccl"]) <= 1, f"Dual libmccl.so mapped: {so_audit}"

    # 2. HBM planner invariants
    p16 = plan_hbm_budget(16)
    p64 = plan_hbm_budget(64)
    assert p16["cpu_adam"] is True and p64["cpu_adam"] is False

    # 3. Context + SymMemPool + SymArena + Window probe
    with CommXContext(
        rank, world, local_rank, dev,
        local_world=local_world,
        build_hier=True,
        enable_mt2_ipc=(local_world > 1),
        mt2_arena_mb=16,
        enable_watchdog=False,
    ) as ctx:
        reg_t = ctx.pool.alloc_registered_tensor((1024, 1024), torch.bfloat16, zero=True)
        assert reg_t.shape == (1024, 1024) and reg_t.dtype == torch.bfloat16

        raw_t = ctx.pool.alloc_raw_tensor((256, 256), torch.float32, zero=True)
        assert float(raw_t.abs().sum().item()) == 0.0

        probe_w = ctx.probe_symmetric_window(reg_t, domain=DOMAIN_WORLD)
        probe_i = ctx.probe_symmetric_window(reg_t, domain=DOMAIN_INTRA) if ctx.has_hier else probe_w
        assert probe_w["win_rc"] == 0 and probe_w["device_api_support"] == 1, f"Bad world probe: {probe_w}"
        assert probe_i["win_rc"] == 0 and probe_i["lsa_rc"] == 0, f"Bad intra probe: {probe_i}"

        if local_world > 1:
            sym_t, peer_ptrs = ctx.pool.alloc_sym_tensor((512, 512), torch.bfloat16, zero=True)
            assert sym_t.data_ptr() % 256 == 0
            assert int(peer_ptrs[local_rank]) != 0
            ctx.pool.reset_sym_arena()

    # 4. Unified MusaCommX facade smoke test
    with MusaCommX(
        rank, world, local_rank, dev,
        local_world=local_world,
        enable_mt2_ipc=False,
        enable_watchdog=False,
    ) as compat:
        t = compat.alloc_registered_tensor(4096, torch.bfloat16, zero=True)
        t.fill_(1.0)
        compat.allreduce_bf16(t)
        compat.drain()
        assert abs(float(t[0].item()) - float(world)) < 0.05

    if rank == 0:
        print(f"[test_allocation] PASSED (world={world}, probe_world={json.dumps(probe_w)}, so_audit={json.dumps(so_audit)})", flush=True)
    cleanup_dist()


if __name__ == "__main__":
    main()
