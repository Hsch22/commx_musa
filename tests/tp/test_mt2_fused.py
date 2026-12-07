"""Engine A unit test: TPBuffer Pull_V2 (MT2 Full-Mesh AR+Res+RMSNorm TP/SP, RS+Accum, AG FP32->BF16)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commx_musa import BucketBuffer, CommXContext, TPBuffer
from utils import bench_ms, cleanup_dist, init_dist


def main() -> None:
    rank, world, local_rank, local_world, dev, _ = init_dist()
    assert local_world > 1, "test_mt2_fused requires local_world >= 2"

    with CommXContext(
        rank, world, local_rank, dev,
        local_world=local_world,
        build_hier=True,
        enable_mt2_ipc=True,
        mt2_arena_mb=128,
        enable_watchdog=False,
    ) as ctx:
        tp = TPBuffer(ctx=ctx)
        bucket = BucketBuffer(ctx=ctx)
        dom_intra = ctx.intra_domain
        torch.manual_seed(1000 + local_rank)

        # 1. RS + BF16 GradAccum (32 MB, overwrite & add)
        n_total = (32 * 1024 * 1024) // 2
        shard = n_total // local_world
        src_sym, src_ptrs = tp.alloc_sym_tensor(n_total, torch.bfloat16)
        src_sym.copy_((torch.randn(n_total, device=dev, dtype=torch.float32) * 0.1).to(torch.bfloat16))
        ref = src_sym.float().clone()
        bucket.allreduce_f32(ref, avg=False, domain=dom_intra)
        ctx.drain()
        ref_sh = ref[local_rank * shard : (local_rank + 1) * shard].to(torch.bfloat16)

        acc = bucket.alloc_registered_tensor(shard, torch.bfloat16, zero=True)
        tp.reducescatter_bf16_accum(src_ptrs, acc, shard, overwrite=True, num_ctas=128, use_v2=True)
        torch.musa.synchronize(dev)
        assert float((acc.float() - ref_sh.float()).abs().max().item()) <= 0.03
        tp.reducescatter_bf16_accum(src_ptrs, acc, shard, overwrite=False, num_ctas=128, use_v2=True)
        torch.musa.synchronize(dev)
        assert float((acc.float() - (ref_sh.float() * 2.0).to(torch.bfloat16).float()).abs().max().item()) <= 0.04

        # 2. AG FP32 -> BF16 (bit-exact 0.0)
        tp.reset_arena()
        ag_dst, ag_ptrs = tp.alloc_sym_tensor(n_total, torch.bfloat16, zero=True)
        fp32_sh = torch.randn(shard, device=dev, dtype=torch.float32) * 0.5
        tp.allgather_fp32_to_bf16(fp32_sh, ag_ptrs, shard, num_ctas=112, use_v2=True)
        torch.musa.synchronize(dev)
        ref_in = bucket.alloc_registered_tensor(shard, torch.bfloat16)
        ref_in.copy_(fp32_sh.to(torch.bfloat16))
        ref_out = bucket.alloc_registered_tensor(n_total, torch.bfloat16)
        bucket.allgather_bf16(ref_out, ref_in, domain=dom_intra)
        ctx.drain()
        assert float((ag_dst.float() - ref_out.float()).abs().max().item()) == 0.0

        # 3. Fused AR/RS + Residual + RMSNorm (TP & SP, 16 MB)
        tp.reset_arena()
        M, D = 2048, 4096
        part, part_ptrs = tp.alloc_sym_tensor((M, D), torch.bfloat16)
        res_o, res_ptrs = tp.alloc_sym_tensor((M, D), torch.bfloat16, zero=True)
        nrm_o, nrm_ptrs = tp.alloc_sym_tensor((M, D), torch.bfloat16, zero=True)
        part.copy_((torch.randn((M, D), device=dev, dtype=torch.float32) * 0.1).to(torch.bfloat16))
        torch.manual_seed(42)
        res_in = (torch.randn((M, D), device=dev, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        gamma = (torch.randn((D,), device=dev, dtype=torch.float32) * 0.1 + 1.0).to(torch.bfloat16)

        ref_ar = bucket.alloc_registered_tensor((M, D), torch.bfloat16)
        ref_ar.copy_(part)
        bucket.allreduce_bf16(ref_ar, domain=dom_intra, paced=False)
        torch.musa.synchronize(dev)
        ref_res = (ref_ar.float() + res_in.float()).to(torch.bfloat16)
        ref_nrm = (ref_res.float() * torch.rsqrt(ref_res.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6) * gamma.float()).to(torch.bfloat16)

        tp.allreduce_residual_rmsnorm(part_ptrs, res_in, gamma, res_ptrs, nrm_ptrs, M=M, sp_sharded_out=False, num_ctas=112, use_v2=True)
        torch.musa.synchronize(dev)
        assert float((res_o.float() - ref_res.float()).abs().max().item()) <= 0.05
        assert float((nrm_o.float() - ref_nrm.float()).abs().max().item()) <= 0.08
        t_tp = bench_ms(lambda: tp.allreduce_residual_rmsnorm(part_ptrs, res_in, gamma, res_ptrs, nrm_ptrs, M=M, sp_sharded_out=False, num_ctas=112, use_v2=True), dev)

        M_sp = M // local_world
        r0 = local_rank * M_sp
        sp_in = res_in[r0 : r0 + M_sp].contiguous()
        tp.allreduce_residual_rmsnorm(part_ptrs, sp_in, gamma, res_ptrs, nrm_ptrs, M=M, sp_sharded_out=True, num_ctas=128, use_v2=True)
        torch.musa.synchronize(dev)
        assert float((res_o[:M_sp].float() - ref_res[r0 : r0 + M_sp].float()).abs().max().item()) <= 0.05
        assert float((nrm_o[:M_sp].float() - ref_nrm[r0 : r0 + M_sp].float()).abs().max().item()) <= 0.08
        t_sp = bench_ms(lambda: tp.allreduce_residual_rmsnorm(part_ptrs, sp_in, gamma, res_ptrs, nrm_ptrs, M=M, sp_sharded_out=True, num_ctas=128, use_v2=True), dev)

        if rank == 0:
            print(f"[test_mt2_fused] PASSED ({json.dumps({'tp_16MB_ms': round(t_tp, 4), 'sp_16MB_ms': round(t_sp, 4)})})", flush=True)

    cleanup_dist()


if __name__ == "__main__":
    main()
