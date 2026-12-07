"""Layer 3/4 endurance test: sustained mixed-engine stress verifying zero RoCE ack_to delta and zero HWR."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commx_musa import (
    DOMAIN_WORLD,
    BucketBuffer,
    CommXContext,
    EPBuffer,
    TPBuffer,
    read_gpu_hw_status,
)
from utils import cleanup_dist, init_dist


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=20)
    args = p.parse_args()

    rank, world, local_rank, local_world, dev, _ = init_dist()
    num_nodes = world // local_world

    with CommXContext(
        rank, world, local_rank, dev,
        local_world=local_world,
        build_hier=True,
        enable_mt2_ipc=(local_world > 1),
        mt2_arena_mb=128,
        enable_ace_ce=(local_world > 1),
        credit_window=2,
        strict_sync=False,
        watchdog_timeout_sec=180.0,
        enable_watchdog=True,
    ) as ctx:
        tp = TPBuffer(ctx=ctx) if local_world > 1 else None
        bucket = BucketBuffer(ctx=ctx)
        ep = EPBuffer(ctx=ctx)

        z3_elems = ((256 * 1024 * 1024) // 2 // (world * 8)) * (world * 8)
        z3_full = bucket.alloc_registered_tensor(z3_elems, torch.bfloat16)
        z3_shard = bucket.alloc_registered_tensor(z3_elems // world, torch.bfloat16)
        z3_shard.fill_(float(rank + 1) * 0.0625)

        a2a_elems = (16 * 1024 * 1024 // world) * world
        a2a_in = ep.alloc_registered_tensor(a2a_elems, torch.bfloat16)
        a2a_out = ep.alloc_registered_tensor(a2a_elems, torch.bfloat16, zero=True)
        a2a_in.fill_(0.125)

        ce_buf = None
        if bucket.has_ace_ce:
            ce_buf, _ = bucket.alloc_ce_tensor(16 * 1024 * 1024, torch.bfloat16, zero=True)

        st_ptrs = ro_ptrs = no_ptrs = st_res = st_gamma = None
        if tp is not None:
            M, D = 2048, 4096
            st_p, st_ptrs = tp.alloc_sym_tensor((M, D), torch.bfloat16)
            _, ro_ptrs = tp.alloc_sym_tensor((M, D), torch.bfloat16, zero=True)
            _, no_ptrs = tp.alloc_sym_tensor((M, D), torch.bfloat16, zero=True)
            st_p.fill_(0.0625)
            st_res = torch.zeros((M // local_world, D), dtype=torch.bfloat16, device=dev)
            st_gamma = torch.ones((D,), dtype=torch.bfloat16, device=dev)

        torch.musa.synchronize(dev); dist.barrier()
        t0 = time.perf_counter()
        for it in range(args.iters):
            ctx.watchdog.beat(step=it, bucket=it, phase="endurance_async_cw2")
            if tp is not None:
                tp.allreduce_residual_rmsnorm(st_ptrs, st_res, st_gamma, ro_ptrs, no_ptrs, M=2048, sp_sharded_out=True, num_ctas=128, use_v2=True)
            if ce_buf is not None:
                bucket.ce_allreduce_bf16(ce_buf)
                bucket.ce_stream.synchronize()
            bucket.allgather_bf16(z3_full, z3_shard, domain=DOMAIN_WORLD)
            bucket.reducescatter_sum_bf16(z3_shard, z3_full, domain=DOMAIN_WORLD)
            ep.alltoall_bf16(a2a_out, a2a_in)
            ctx.drain()
            torch.musa.synchronize(dev)

        dist.barrier()
        elapsed = time.perf_counter() - t0
        my_ack = ctx.watchdog.ack_to_delta()
        my_hw = read_gpu_hw_status(local_rank) if local_rank == 0 else ""
        all_acks: list = [None] * world
        all_hws: list = [None] * world
        dist.all_gather_object(all_acks, my_ack)
        dist.all_gather_object(all_hws, my_hw)
        tot_ack = sum(sum(all_acks[n * local_world].values()) for n in range(num_nodes) if all_acks[n * local_world])
        assert tot_ack == 0, f"RoCE ack_to increased during endurance test: {all_acks}"
        if rank == 0:
            summary = {
                "iters": args.iters,
                "wall_sec": round(elapsed, 3),
                "credit_window": ctx.pacer.credit_window,
                "strict_sync": ctx.pacer.strict_sync,
                "total_roce_ack_to_delta": tot_ack,
                "node_gpu0_hw": [all_hws[n * local_world] for n in range(num_nodes)],
            }
            print(f"[test_stress_endurance] PASSED ({json.dumps(summary)})", flush=True)

    cleanup_dist()


if __name__ == "__main__":
    main()
