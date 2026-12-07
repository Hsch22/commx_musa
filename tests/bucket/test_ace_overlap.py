"""Engine A-CE unit test: BucketBuffer Zero-MP Copy Engine parity & concurrent BF16 GEMM overlap."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commx_musa import BucketBuffer
from utils import bench_wall_ms, cleanup_dist, init_dist


def main() -> None:
    rank, world, local_rank, local_world, dev, _ = init_dist()
    assert local_world > 1, "test_ace_overlap requires local_world >= 2"

    with BucketBuffer(build_hier=True, enable_ace_ce=True, enable_watchdog=False) as bucket:
        assert bucket.has_ace_ce and bucket.ctx.ace_ce_enabled == 1
        dom_intra = bucket.ctx.intra_domain

        cnt = 32 * 1024 * 1024  # 64 MB BF16
        sh = cnt // local_world
        ce_a, _ = bucket.alloc_ce_tensor(cnt, torch.bfloat16)
        ce_b, _ = bucket.alloc_ce_tensor(cnt, torch.bfloat16)
        def_a = bucket.alloc_registered_tensor(cnt, torch.bfloat16, domain=dom_intra)

        torch.manual_seed(300 + local_rank)
        seed = (torch.randn(cnt, device=dev, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        ref = seed.float().clone()
        bucket.allreduce_f32(ref, avg=False, domain=dom_intra)
        bucket.drain()
        ref_bf = ref.to(torch.bfloat16)

        ce_a.copy_(seed); torch.musa.synchronize(dev)
        bucket.ce_allreduce_bf16(ce_a)
        bucket.ce_stream.synchronize()
        assert float((ce_a.float() - ref_bf.float()).abs().max().item()) <= 0.05

        ce_a.copy_(seed); ce_b.zero_(); torch.musa.synchronize(dev)
        bucket.ce_reducescatter_sum_bf16(ce_b[:sh], ce_a)
        bucket.ce_stream.synchronize()
        assert float((ce_b[:sh].float() - ref_bf[local_rank * sh : (local_rank + 1) * sh].float()).abs().max().item()) <= 0.05

        # Concurrent BF16 GEMM overlap check
        s_comp = torch.musa.Stream(dev, priority=0)
        s_def = torch.musa.Stream(dev, priority=-2)
        A = torch.randn(4096, 4096, dtype=torch.bfloat16, device=dev) * 0.02
        B = torch.randn(4096, 4096, dtype=torch.bfloat16, device=dev) * 0.02
        C = torch.empty(4096, 4096, dtype=torch.bfloat16, device=dev)

        def run_ov(comm_fn, st):
            ev = torch.musa.Event(); ev.record()
            s_comp.wait_event(ev); st.wait_event(ev)
            with torch.musa.stream(s_comp):
                for _ in range(4):
                    torch.mm(A, B, out=C)
            comm_fn(st)
            s_comp.synchronize(); st.synchronize()

        t_def = bench_wall_ms(lambda: run_ov(lambda s: bucket.allreduce_bf16(def_a, domain=dom_intra, paced=False, stream=s), s_def), dev, warmup=3, iters=12)
        t_ce = bench_wall_ms(lambda: run_ov(lambda s: bucket.ce_allreduce_bf16(ce_a, stream=s), bucket.ce_stream), dev, warmup=3, iters=12)
        assert t_ce < t_def, f"Expected CE overlap ({t_ce:.3f}ms) faster than default ({t_def:.3f}ms)"

        if rank == 0:
            print(f"[test_ace_overlap] PASSED ({json.dumps({'ov_def_ms': round(t_def, 3), 'ov_ce_ms': round(t_ce, 3), 'speedup': round(t_def / t_ce, 2)})})", flush=True)

    cleanup_dist()


if __name__ == "__main__":
    main()
