"""Engine B unit test: BucketBuffer multi-node Flat Multi-Rail Ring vs Hier2D + vectorized 64-bit helpers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commx_musa import DOMAIN_WORLD, BucketBuffer
from utils import bench_ms, cleanup_dist, init_dist


def main() -> None:
    rank, world, local_rank, local_world, dev, _ = init_dist()

    with BucketBuffer(build_hier=True, enable_ace_ce=False, enable_watchdog=False) as bucket:
        results = {}
        for mb in [128, 770]:
            n_elems = ((mb * 1024 * 1024) // 2 // (world * 8)) * (world * 8)
            full_b = bucket.alloc_registered_tensor(n_elems, torch.bfloat16)
            shard_b = bucket.alloc_registered_tensor(n_elems // world, torch.bfloat16)
            mid_b = bucket.alloc_registered_tensor(n_elems // local_world, torch.bfloat16) if bucket.has_hier else None

            shard_b.fill_(float(rank + 1) * 0.0625)
            bucket.allgather_bf16(full_b, shard_b, domain=DOMAIN_WORLD)
            bucket.drain()
            assert abs(float(full_b[0].item()) - 0.0625) < 1e-4
            assert abs(float(full_b[-1].item()) - float(world) * 0.0625) < 2e-2

            nbytes = n_elems * 2
            bus_f = (world - 1) / world
            t_ag = bench_ms(lambda: (bucket.allgather_bf16(full_b, shard_b), bucket.drain()), dev, warmup=2, iters=8) * 1e-3
            t_rs = bench_ms(lambda: (bucket.reducescatter_sum_bf16(shard_b, full_b), bucket.drain()), dev, warmup=2, iters=8) * 1e-3
            entry = {
                "ag_flat_busbw_GBps": round((nbytes / t_ag) * bus_f / 1e9, 2),
                "rs_flat_busbw_GBps": round((nbytes / t_rs) * bus_f / 1e9, 2),
            }
            if bucket.has_hier and mid_b is not None:
                shard_b.fill_(float(rank + 1) * 0.0625)
                bucket.hier_allgather_bf16(full_b, shard_b, mid_b)
                bucket.drain()
                assert abs(float(full_b[0].item()) - 0.0625) < 1e-4
                bucket.hier_reducescatter_sum_bf16(shard_b, full_b, mid_b)
                bucket.drain()
                t_ag_h = bench_ms(lambda: (bucket.hier_allgather_bf16(full_b, shard_b, mid_b), bucket.drain()), dev, warmup=2, iters=8) * 1e-3
                entry["ag_hier2d_busbw_GBps"] = round((nbytes / t_ag_h) * bus_f / 1e9, 2)
            results[f"{mb}MB"] = entry
            del full_b, shard_b, mid_b

        # Verify vectorized local helpers
        f32 = torch.randn(65536, device=dev, dtype=torch.float32)
        bf_a = torch.empty(65536, device=dev, dtype=torch.bfloat16)
        bucket.fp32_to_bf16_vec(f32, bf_a)
        torch.musa.synchronize(dev)
        assert float((bf_a.float() - f32.to(torch.bfloat16).float()).abs().max().item()) == 0.0

        bf_b = bf_a.clone()
        bucket.bf16_add_inplace_vec(bf_b, bf_a)
        torch.musa.synchronize(dev)
        assert float((bf_b.float() - (bf_a.float() * 2.0).to(torch.bfloat16).float()).abs().max().item()) <= 1e-2

        f32_out = torch.empty_like(f32)
        bucket.f32_scale_copy_vec(f32, f32_out, 0.25)
        torch.musa.synchronize(dev)
        assert float((f32_out - f32 * 0.25).abs().max().item()) < 1e-6

        if rank == 0:
            print(f"[test_zero3_bucket] PASSED ({json.dumps(results)})", flush=True)

    cleanup_dist()


if __name__ == "__main__":
    main()
