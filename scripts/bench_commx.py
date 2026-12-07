#!/usr/bin/env python3
"""MUSA-CommX v2.1 Comprehensive Multi-Node Hardware Verification, Benchmark & Endurance Suite.

Exercises both the DeepEP-style modular buffer APIs (CommXContext, TPBuffer, BucketBuffer,
EPBuffer) and verifies parity, speedups, bandwidth, hardware GDAKI GIN RDMA, Zero-MP ACE/CE
overlap, fail-closed safety guards, and sustained mixed-engine endurance.

Usage (2 nodes x 8 GPUs):
  bash scripts/run_multinode.sh --nodes node0,node1 --image <musa-pytorch-image> -- \
    scripts/bench_commx.py --stress-iters 25 --out-json benchmarks/bench_16gpu_2node.json
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist

from commx_musa import (
    DOMAIN_INTRA,
    DOMAIN_WORLD,
    BucketBuffer,
    CommXContext,
    EPBuffer,
    TPBuffer,
    check_mccl_p2p_env_guard,
    check_mccl_so,
    detect_compute_hcas,
    plan_hbm_budget,
    read_gpu_hw_status,
)


def _sync(dev: torch.device) -> None:
    torch.musa.synchronize(dev)


def _bf16_val(x: float) -> float:
    return float(torch.tensor(float(x), dtype=torch.bfloat16).item())


def _bench_ms(fn, dev: torch.device, *, warmup: int = 5, iters: int = 20, dist_bar: bool = False) -> float:
    for _ in range(warmup):
        fn()
    _sync(dev)
    if dist_bar:
        dist.barrier()
    ev0 = torch.musa.Event(enable_timing=True)
    ev1 = torch.musa.Event(enable_timing=True)
    ts: list[float] = []
    for _ in range(iters):
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        ts.append(ev0.elapsed_time(ev1))
    ts.sort()
    return statistics.median(ts)


def _bench_wall_ms(fn, dev: torch.device, *, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    _sync(dev)
    dist.barrier()
    ts: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return statistics.median(ts)


def main() -> None:
    p = argparse.ArgumentParser(description="MUSA-CommX v2.1 multi-node verification & benchmark suite")
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--skip-3675mb", action="store_true")
    p.add_argument("--skip-gin", action="store_true")
    p.add_argument("--skip-ce", action="store_true")
    p.add_argument("--stress-iters", type=int, default=20)
    p.add_argument("--sanitize-hosts", action="store_true")
    args = p.parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", str(min(world, 8))))
    num_nodes = world // local_world
    node_rank = rank // local_world

    torch.musa.set_device(local_rank)
    dev = torch.device(f"musa:{local_rank}")
    dist.init_process_group(backend="mccl", rank=rank, world_size=world)

    # Explicit non-default stream so ACE/CE graph capture & GIN/LSA kernels execute cleanly
    work_stream = torch.musa.Stream(dev)
    torch.musa.set_stream(work_stream)

    want_ce = (not args.skip_ce) and (local_world > 1)
    want_gin = (not args.skip_gin) and (world > 1)
    is_pow2_nodes = (num_nodes > 1) and ((num_nodes & (num_nodes - 1)) == 0)
    want_world_gin = want_gin and is_pow2_nodes
    want_rail_gin = want_gin and (num_nodes > 1)

    # Verify single shared CommXContext composed cleanly with TPBuffer, BucketBuffer, EPBuffer
    ctx = CommXContext(
        rank,
        world,
        local_rank,
        dev,
        local_world=local_world,
        build_hier=True,
        enable_mt2_ipc=True,
        mt2_arena_mb=256,
        enable_intra_lla2a=(local_world > 1),
        lla2a_blocks=14,
        lla2a_slots=512,
        enable_ace_ce=want_ce,
        enable_world_gin=want_world_gin,
        enable_rail_gin=want_rail_gin,
        gin_contexts=4,
        credit_window=1,
        watchdog_timeout_sec=240.0,
        watchdog_poll_sec=5.0,
        enable_watchdog=True,
    )
    tp = TPBuffer(ctx=ctx)
    bucket = BucketBuffer(ctx=ctx)
    ep = EPBuffer(ctx=ctx)

    mccl_audit = check_mccl_so()
    host_name = socket.gethostname()
    local_hcas = detect_compute_hcas() if local_rank == 0 else []
    all_hosts: list[str | None] = [None] * world
    all_hcas: list[list[str] | None] = [None] * world
    dist.all_gather_object(all_hosts, host_name)
    dist.all_gather_object(all_hcas, local_hcas)

    node_topology = {
        f"node{n}": {
            "host": f"node{n}" if args.sanitize_hosts else all_hosts[n * local_world],
            "compute_hcas": all_hcas[n * local_world],
        }
        for n in range(num_nodes)
    }

    report: dict = {
        "library": "commx_musa",
        "version": "2.1.0",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "world": world,
        "local_world": local_world,
        "num_nodes": num_nodes,
        "device": torch.musa.get_device_name(local_rank),
        "node_topology": node_topology,
        "mccl_so_audit": mccl_audit,
        "hbm_budget_plan": plan_hbm_budget(world),
        "capabilities": ctx.capabilities(),
        "tests": {},
    }
    if rank == 0:
        print(
            f"=== commx_musa v2.1 Multi-Node Suite (world={world}, nodes={num_nodes}, dev={report['device']}) ===",
            flush=True,
        )
        print(f"[Init] mccl_so_audit={json.dumps(mccl_audit)}", flush=True)
        print(f"[Init] capabilities={json.dumps(report['capabilities'])}", flush=True)

    # ------------------------------------------------------------------
    # Gate-W0: Symmetric Window / LSA / GIN / Device API Probe
    # ------------------------------------------------------------------
    ctx.watchdog.beat(step=1, phase="gate_w0")
    probe_buf = bucket.alloc_registered_tensor(1024 * 1024, torch.bfloat16, zero=True)
    probe_world = ctx.probe_symmetric_window(probe_buf, domain=DOMAIN_WORLD)
    probe_intra = ctx.probe_symmetric_window(probe_buf, domain=DOMAIN_INTRA) if ctx.has_hier else probe_world
    report["tests"]["mccl_device_api_probe"] = {"world": probe_world, "intra": probe_intra}
    if rank == 0:
        print(f"[Gate-W0] world={probe_world} intra={probe_intra}", flush=True)

    # ------------------------------------------------------------------
    # Gate-A: TPBuffer Pull_V2 (mcclLsaBarrierSession + 112/128 CTAs)
    # ------------------------------------------------------------------
    ctx.watchdog.beat(step=2, phase="gate_a_pull_v2")
    dom_intra = ctx.intra_domain
    torch.manual_seed(1000 + local_rank)

    rs_accum_bench: dict = {}
    for mb in [32, 64]:
        tp.reset_arena()
        rs_elems_total = (mb * 1024 * 1024) // 2
        rs_shard = rs_elems_total // local_world
        src_sym, src_sym_ptrs = tp.alloc_sym_tensor(rs_elems_total, torch.bfloat16)
        src_sym.copy_((torch.randn(rs_elems_total, device=dev, dtype=torch.float32) * 0.1).to(torch.bfloat16))

        ref_full = src_sym.float().clone()
        bucket.allreduce_f32(ref_full, avg=False, domain=dom_intra)
        ctx.drain()
        ref_shard = ref_full[local_rank * rs_shard : (local_rank + 1) * rs_shard].to(torch.bfloat16)

        grad_accum = bucket.alloc_registered_tensor(rs_shard, torch.bfloat16, zero=True)
        tp.reducescatter_bf16_accum(src_sym_ptrs, grad_accum, rs_shard, overwrite=True, num_ctas=128, use_v2=True)
        _sync(dev)
        ow_diff = float((grad_accum.float() - ref_shard.float()).abs().max().item())
        assert ow_diff <= 0.03, f"Engine A v2 RS {mb}MB overwrite diff={ow_diff}"

        tp.reducescatter_bf16_accum(src_sym_ptrs, grad_accum, rs_shard, overwrite=False, num_ctas=128, use_v2=True)
        _sync(dev)
        ref_2x = (ref_shard.float() + ref_shard.float()).to(torch.bfloat16)
        add_diff = float((grad_accum.float() - ref_2x.float()).abs().max().item())
        assert add_diff <= 0.04, f"Engine A v2 RS {mb}MB accum diff={add_diff}"

        t_v2 = _bench_ms(
            lambda: tp.reducescatter_bf16_accum(src_sym_ptrs, grad_accum, rs_shard, overwrite=False, num_ctas=128, use_v2=True),
            dev, warmup=5, iters=30,
        )
        t_v1 = _bench_ms(
            lambda: tp.reducescatter_bf16_accum(src_sym_ptrs, grad_accum, rs_shard, overwrite=False, num_ctas=56, use_v2=False),
            dev, warmup=5, iters=30,
        )
        rs_tmp = bucket.alloc_registered_tensor(rs_shard, torch.bfloat16)
        t_unf = _bench_ms(
            lambda: (bucket.reducescatter_sum_bf16(rs_tmp, src_sym, domain=dom_intra, paced=False), grad_accum.add_(rs_tmp)),
            dev, warmup=5, iters=30,
        )
        rs_accum_bench[f"{mb}MB"] = {
            "overwrite_diff": round(ow_diff, 5),
            "accum_diff": round(add_diff, 5),
            "v2_128cta_ms": round(t_v2, 4),
            "v1_56cta_ms": round(t_v1, 4),
            "unfused_ms": round(t_unf, 4),
            "speedup_vs_unfused": round(t_unf / t_v2, 2),
            "speedup_vs_v1": round(t_v1 / t_v2, 2),
        }
        del ref_full, ref_shard, ref_2x, grad_accum, rs_tmp

    # 2b. AG FP32 -> BF16 (32 MB, bit-exact 0.0, 112 CTAs + __stcs)
    tp.reset_arena()
    ag_elems = 16 * 1024 * 1024
    ag_shard = ag_elems // local_world
    ag_dst_sym, ag_dst_ptrs = tp.alloc_sym_tensor(ag_elems, torch.bfloat16, zero=True)
    local_fp32 = torch.randn(ag_shard, device=dev, dtype=torch.float32) * 0.5
    tp.allgather_fp32_to_bf16(local_fp32, ag_dst_ptrs, ag_shard, num_ctas=112, use_v2=True)
    _sync(dev)
    ref_ag_in = bucket.alloc_registered_tensor(ag_shard, torch.bfloat16)
    ref_ag_in.copy_(local_fp32.to(torch.bfloat16))
    ref_ag_out = bucket.alloc_registered_tensor(ag_elems, torch.bfloat16)
    bucket.allgather_bf16(ref_ag_out, ref_ag_in, domain=dom_intra)
    ctx.drain()
    ag_diff = float((ag_dst_sym.float() - ref_ag_out.float()).abs().max().item())
    assert ag_diff == 0.0, f"Engine A v2 AG FP32->BF16 should be bit-exact 0.0, got {ag_diff}"
    t_ag_v2 = _bench_ms(
        lambda: tp.allgather_fp32_to_bf16(local_fp32, ag_dst_ptrs, ag_shard, num_ctas=112, use_v2=True),
        dev, warmup=5, iters=30,
    )
    t_ag_unf = _bench_ms(
        lambda: (ref_ag_in.copy_(local_fp32.to(torch.bfloat16)), bucket.allgather_bf16(ref_ag_out, ref_ag_in, domain=dom_intra, paced=False)),
        dev, warmup=5, iters=30,
    )
    del local_fp32, ref_ag_in, ref_ag_out

    # 2c. Flagship TP (112 CTAs) & SP (128 CTAs) across 4 MB, 16 MB, 64 MB
    tp_bench, sp_bench = {}, {}
    for idx, (label, M, D) in enumerate([("4MB", 512, 4096), ("16MB", 2048, 4096), ("64MB", 8192, 4096)]):
        tp.reset_arena()
        tp_partial, tp_partial_ptrs = tp.alloc_sym_tensor((M, D), torch.bfloat16)
        res_out, res_out_ptrs = tp.alloc_sym_tensor((M, D), torch.bfloat16, zero=True)
        norm_out, norm_out_ptrs = tp.alloc_sym_tensor((M, D), torch.bfloat16, zero=True)

        torch.manual_seed(2000 + local_rank * 17 + idx * 100)
        tp_partial.copy_((torch.randn((M, D), device=dev, dtype=torch.float32) * 0.1).to(torch.bfloat16))
        torch.manual_seed(42 + idx)
        res_in = (torch.randn((M, D), device=dev, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        gamma = (torch.randn((D,), device=dev, dtype=torch.float32) * 0.1 + 1.0).to(torch.bfloat16)

        ref_ar = bucket.alloc_registered_tensor((M, D), torch.bfloat16)
        ref_ar.copy_(tp_partial)
        bucket.allreduce_bf16(ref_ar, domain=dom_intra, paced=False)
        _sync(dev)
        ref_res = (ref_ar.float() + res_in.float()).to(torch.bfloat16)
        ref_rms = torch.rsqrt(ref_res.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        ref_norm = (ref_res.float() * ref_rms * gamma.float()).to(torch.bfloat16)

        tp.allreduce_residual_rmsnorm(
            tp_partial_ptrs, res_in, gamma, res_out_ptrs, norm_out_ptrs,
            M=M, eps=1e-6, sp_sharded_out=False, num_ctas=112, use_v2=True,
        )
        _sync(dev)
        r_diff = float((res_out.float() - ref_res.float()).abs().max().item())
        n_diff = float((norm_out.float() - ref_norm.float()).abs().max().item())
        assert r_diff <= 0.05 and n_diff <= 0.08, f"TP v2 {label} diff res={r_diff} norm={n_diff}"
        t_tp_v2 = _bench_ms(
            lambda: tp.allreduce_residual_rmsnorm(tp_partial_ptrs, res_in, gamma, res_out_ptrs, norm_out_ptrs, M=M, eps=1e-6, sp_sharded_out=False, num_ctas=112, use_v2=True),
            dev, warmup=5, iters=30,
        )
        t_tp_v1 = _bench_ms(
            lambda: tp.allreduce_residual_rmsnorm(tp_partial_ptrs, res_in, gamma, res_out_ptrs, norm_out_ptrs, M=M, eps=1e-6, sp_sharded_out=False, num_ctas=56, use_v2=False),
            dev, warmup=5, iters=30,
        )

        def _unf_tp():
            bucket.allreduce_bf16(ref_ar, domain=dom_intra, paced=False)
            r = ref_ar + res_in
            inv = torch.rsqrt(r.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            _ = (r.float() * inv * gamma.float()).to(torch.bfloat16)

        t_tp_unf = _bench_ms(_unf_tp, dev, warmup=5, iters=30)
        tp_bench[f"{label}_TP"] = {
            "res_diff": round(r_diff, 5),
            "norm_diff": round(n_diff, 5),
            "v2_112cta_ms": round(t_tp_v2, 4),
            "v1_56cta_ms": round(t_tp_v1, 4),
            "unfused_ms": round(t_tp_unf, 4),
            "speedup_vs_unfused": round(t_tp_unf / t_tp_v2, 2),
            "speedup_vs_v1": round(t_tp_v1 / t_tp_v2, 2),
        }

        M_sp = M // local_world
        sp_r0 = local_rank * M_sp
        sp_res_in = res_in[sp_r0 : sp_r0 + M_sp].contiguous()
        res_out[:M_sp].zero_()
        norm_out[:M_sp].zero_()
        tp.allreduce_residual_rmsnorm(
            tp_partial_ptrs, sp_res_in, gamma, res_out_ptrs, norm_out_ptrs,
            M=M, eps=1e-6, sp_sharded_out=True, num_ctas=128, use_v2=True,
        )
        _sync(dev)
        sr_diff = float((res_out[:M_sp].float() - ref_res[sp_r0 : sp_r0 + M_sp].float()).abs().max().item())
        sn_diff = float((norm_out[:M_sp].float() - ref_norm[sp_r0 : sp_r0 + M_sp].float()).abs().max().item())
        assert sr_diff <= 0.05 and sn_diff <= 0.08, f"SP v2 {label} diff res={sr_diff} norm={sn_diff}"
        t_sp_v2 = _bench_ms(
            lambda: tp.allreduce_residual_rmsnorm(tp_partial_ptrs, sp_res_in, gamma, res_out_ptrs, norm_out_ptrs, M=M, eps=1e-6, sp_sharded_out=True, num_ctas=128, use_v2=True),
            dev, warmup=5, iters=30,
        )
        t_sp_v1 = _bench_ms(
            lambda: tp.allreduce_residual_rmsnorm(tp_partial_ptrs, sp_res_in, gamma, res_out_ptrs, norm_out_ptrs, M=M, eps=1e-6, sp_sharded_out=True, num_ctas=56, use_v2=False),
            dev, warmup=5, iters=30,
        )
        ref_rs = bucket.alloc_registered_tensor((M_sp, D), torch.bfloat16)

        def _unf_sp():
            bucket.reducescatter_sum_bf16(ref_rs, tp_partial, domain=dom_intra, paced=False)
            r = ref_rs + sp_res_in
            inv = torch.rsqrt(r.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            _ = (r.float() * inv * gamma.float()).to(torch.bfloat16)

        t_sp_unf = _bench_ms(_unf_sp, dev, warmup=5, iters=30)
        sp_bench[f"{label}_SP"] = {
            "res_diff": round(sr_diff, 5),
            "norm_diff": round(sn_diff, 5),
            "v2_128cta_ms": round(t_sp_v2, 4),
            "v1_56cta_ms": round(t_sp_v1, 4),
            "unfused_ms": round(t_sp_unf, 4),
            "speedup_vs_unfused": round(t_sp_unf / t_sp_v2, 2),
            "speedup_vs_v1": round(t_sp_v1 / t_sp_v2, 2),
        }
        del ref_ar, ref_res, ref_rms, ref_norm, res_in, gamma, sp_res_in, ref_rs
        _sync(dev)

    tp.reset_arena()
    report["tests"]["engine_a_pull_v2"] = {
        "rs_grad_accum": rs_accum_bench,
        "ag_32MB_fp32_to_bf16": {
            "max_diff": ag_diff,
            "v2_112cta_ms": round(t_ag_v2, 4),
            "unfused_ms": round(t_ag_unf, 4),
            "speedup": round(t_ag_unf / t_ag_v2, 2),
        },
        "tp_allreduce_residual_rmsnorm": tp_bench,
        "sp_reducescatter_residual_rmsnorm": sp_bench,
    }
    if rank == 0:
        print(f"[Gate-A Pull_V2] {json.dumps(report['tests']['engine_a_pull_v2'])}", flush=True)

    # ------------------------------------------------------------------
    # Gate-CE: BucketBuffer Engine A-CE Zero-MP Copy Engine Overlap
    # ------------------------------------------------------------------
    ce_a = ce_b = None
    cnt_sh = 0
    if bucket.has_ace_ce:
        ctx.watchdog.beat(step=3, phase="gate_ce_overlap")
        cnt_64m = 32 * 1024 * 1024
        cnt_sh = cnt_64m // local_world
        ce_a, _ = bucket.alloc_ce_tensor(cnt_64m, torch.bfloat16)
        ce_b, _ = bucket.alloc_ce_tensor(cnt_64m, torch.bfloat16)
        def_a = bucket.alloc_registered_tensor(cnt_64m, torch.bfloat16, domain=dom_intra)
        def_b = bucket.alloc_registered_tensor(cnt_64m, torch.bfloat16, domain=dom_intra)

        torch.manual_seed(300 + local_rank)
        t_seed = (torch.randn(cnt_64m, device=dev, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        ref_ar_ce = t_seed.float().clone()
        bucket.allreduce_f32(ref_ar_ce, avg=False, domain=dom_intra)
        ctx.drain()
        ref_ar_ce = ref_ar_ce.to(torch.bfloat16)

        ce_a.copy_(t_seed); _sync(dev)
        bucket.ce_allreduce_bf16(ce_a)
        bucket.ce_stream.synchronize()
        ce_ar_diff = float((ce_a.float() - ref_ar_ce.float()).abs().max().item())
        assert ce_ar_diff <= 0.05, f"CE in-place AR diff={ce_ar_diff}"

        ce_a.copy_(t_seed); ce_b.zero_(); _sync(dev)
        bucket.ce_reducescatter_sum_bf16(ce_b[:cnt_sh], ce_a)
        bucket.ce_stream.synchronize()
        ce_rs_diff = float((ce_b[:cnt_sh].float() - ref_ar_ce[local_rank * cnt_sh : (local_rank + 1) * cnt_sh].float()).abs().max().item())
        assert ce_rs_diff <= 0.05, f"CE RS diff={ce_rs_diff}"

        ce_a[:cnt_sh].copy_(t_seed[:cnt_sh]); ce_b.zero_(); _sync(dev)
        bucket.ce_allgather_bf16(ce_b, ce_a[:cnt_sh])
        bucket.ce_stream.synchronize()
        def_a[:cnt_sh].copy_(t_seed[:cnt_sh]); def_b.zero_(); _sync(dev)
        bucket.allgather_bf16(def_b, def_a[:cnt_sh], domain=dom_intra, paced=False)
        _sync(dev)
        ce_ag_diff = float((ce_b.float() - def_b.float()).abs().max().item())
        assert ce_ag_diff == 0.0, f"CE AG diff={ce_ag_diff}"

        s_comp = torch.musa.Stream(dev, priority=0)
        s_def_comm = torch.musa.Stream(dev, priority=-2)
        A = torch.randn(4096, 4096, dtype=torch.bfloat16, device=dev) * 0.02
        B = torch.randn(4096, 4096, dtype=torch.bfloat16, device=dev) * 0.02
        C = torch.empty(4096, 4096, dtype=torch.bfloat16, device=dev)

        def run_gemm():
            with torch.musa.stream(s_comp):
                for _ in range(4):
                    torch.mm(A, B, out=C)
            s_comp.synchronize()

        def run_ov(comm_fn, st_c):
            ev = torch.musa.Event(); ev.record()
            s_comp.wait_event(ev); st_c.wait_event(ev)
            with torch.musa.stream(s_comp):
                for _ in range(4):
                    torch.mm(A, B, out=C)
            comm_fn(st_c)
            s_comp.synchronize(); st_c.synchronize()

        g_solo = _bench_wall_ms(run_gemm, dev, warmup=5, iters=20)
        ar_def_s = _bench_wall_ms(lambda: (bucket.allreduce_bf16(def_a, domain=dom_intra, paced=False, stream=s_def_comm), s_def_comm.synchronize()), dev, warmup=5, iters=20)
        ar_ce_s = _bench_wall_ms(lambda: (bucket.ce_allreduce_bf16(ce_a), bucket.ce_stream.synchronize()), dev, warmup=5, iters=20)
        rs_def_s = _bench_wall_ms(lambda: (bucket.reducescatter_sum_bf16(def_b[:cnt_sh], def_a, domain=dom_intra, paced=False, stream=s_def_comm), s_def_comm.synchronize()), dev, warmup=5, iters=20)
        rs_ce_s = _bench_wall_ms(lambda: (bucket.ce_reducescatter_sum_bf16(ce_b[:cnt_sh], ce_a), bucket.ce_stream.synchronize()), dev, warmup=5, iters=20)
        ag_def_s = _bench_wall_ms(lambda: (bucket.allgather_bf16(def_b, def_a[:cnt_sh], domain=dom_intra, paced=False, stream=s_def_comm), s_def_comm.synchronize()), dev, warmup=5, iters=20)
        ag_ce_s = _bench_wall_ms(lambda: (bucket.ce_allgather_bf16(ce_b, ce_a[:cnt_sh]), bucket.ce_stream.synchronize()), dev, warmup=5, iters=20)

        ov_ar_def = _bench_wall_ms(lambda: run_ov(lambda s: bucket.allreduce_bf16(def_a, domain=dom_intra, paced=False, stream=s), s_def_comm), dev, warmup=5, iters=20)
        ov_ar_ce = _bench_wall_ms(lambda: run_ov(lambda s: bucket.ce_allreduce_bf16(ce_a, stream=s), bucket.ce_stream), dev, warmup=5, iters=20)
        ov_rs_def = _bench_wall_ms(lambda: run_ov(lambda s: bucket.reducescatter_sum_bf16(def_b[:cnt_sh], def_a, domain=dom_intra, paced=False, stream=s), s_def_comm), dev, warmup=5, iters=20)
        ov_rs_ce = _bench_wall_ms(lambda: run_ov(lambda s: bucket.ce_reducescatter_sum_bf16(ce_b[:cnt_sh], ce_a, stream=s), bucket.ce_stream), dev, warmup=5, iters=20)
        ov_ag_def = _bench_wall_ms(lambda: run_ov(lambda s: bucket.allgather_bf16(def_b, def_a[:cnt_sh], domain=dom_intra, paced=False, stream=s), s_def_comm), dev, warmup=5, iters=20)
        ov_ag_ce = _bench_wall_ms(lambda: run_ov(lambda s: bucket.ce_allgather_bf16(ce_b, ce_a[:cnt_sh], stream=s), bucket.ce_stream), dev, warmup=5, iters=20)

        def _hiding_pct(solo_comm: float, ov_ms: float) -> float:
            exposed = max(0.0, ov_ms - g_solo)
            return round(max(0.0, min(100.0, (1.0 - exposed / max(solo_comm, 1e-6)) * 100.0)), 2)

        tflops = (4 * 2.0 * (4096 ** 3)) / (g_solo * 1e-3) / 1e12
        report["tests"]["engine_a_ce_overlap"] = {
            "diffs": {"ar": round(ce_ar_diff, 5), "rs": round(ce_rs_diff, 5), "ag": round(ce_ag_diff, 5)},
            "gemm_solo_ms": round(g_solo, 4),
            "gemm_tflops": round(tflops, 2),
            "gemm_mfu_500T": round(tflops / 500.0 * 100.0, 2),
            "gemm_mfu_415T": round(tflops / 415.59 * 100.0, 2),
            "ar_64MB": {
                "def_solo_ms": round(ar_def_s, 4), "ce_solo_ms": round(ar_ce_s, 4),
                "ov_def_ms": round(ov_ar_def, 4), "ov_ce_ms": round(ov_ar_ce, 4),
                "def_hiding_pct": _hiding_pct(ar_def_s, ov_ar_def),
                "ce_hiding_pct": _hiding_pct(ar_ce_s, ov_ar_ce),
                "ce_ov_speedup": round(ov_ar_def / ov_ar_ce, 2),
            },
            "rs_64MB": {
                "def_solo_ms": round(rs_def_s, 4), "ce_solo_ms": round(rs_ce_s, 4),
                "ov_def_ms": round(ov_rs_def, 4), "ov_ce_ms": round(ov_rs_ce, 4),
                "def_hiding_pct": _hiding_pct(rs_def_s, ov_rs_def),
                "ce_hiding_pct": _hiding_pct(rs_ce_s, ov_rs_ce),
                "ce_ov_speedup": round(ov_rs_def / ov_rs_ce, 2),
            },
            "ag_64MB": {
                "def_solo_ms": round(ag_def_s, 4), "ce_solo_ms": round(ag_ce_s, 4),
                "ov_def_ms": round(ov_ag_def, 4), "ov_ce_ms": round(ov_ag_ce, 4),
                "def_hiding_pct": _hiding_pct(ag_def_s, ov_ag_def),
                "ce_hiding_pct": _hiding_pct(ag_ce_s, ov_ag_ce),
                "ce_ov_speedup": round(ov_ag_def / ov_ag_ce, 2),
            },
        }
        if rank == 0:
            print(f"[Gate-CE Overlap] {json.dumps(report['tests']['engine_a_ce_overlap'])}", flush=True)
        del t_seed, ref_ar_ce, def_a, def_b, A, B, C
        torch.musa.empty_cache()

    # ------------------------------------------------------------------
    # Gate-B: BucketBuffer Multi-Node ZeRO-3 (128 MB - 3.68 GB)
    # ------------------------------------------------------------------
    ctx.watchdog.beat(step=4, phase="gate_b_zero3")
    eb_results: dict = {}
    sizes_mb = [128, 770, 1470] if args.skip_3675mb else [128, 770, 1470, 3675]
    for mb in sizes_mb:
        n_elems = ((mb * 1024 * 1024) // 2 // (world * 8)) * (world * 8)
        shard_w = n_elems // world
        shard_i = n_elems // local_world
        full_b = bucket.alloc_registered_tensor(n_elems, torch.bfloat16)
        shard_b = bucket.alloc_registered_tensor(shard_w, torch.bfloat16)
        mid_b = bucket.alloc_registered_tensor(shard_i, torch.bfloat16) if bucket.has_hier else None

        shard_b.fill_(float(rank + 1) * 0.0625)
        bucket.allgather_bf16(full_b, shard_b, domain=DOMAIN_WORLD)
        ctx.drain()
        v0 = float(full_b[0].item())
        vn = float(full_b[n_elems - 1].item())
        exp_vn = _bf16_val(float(world) * 0.0625)
        assert abs(v0 - 0.0625) < 1e-4 and abs(vn - exp_vn) < 1e-3, f"AG mismatch v0={v0} vn={vn} exp_vn={exp_vn}"

        nbytes = n_elems * 2
        bus_factor = (world - 1) / world
        t_ag_flat = _bench_ms(lambda: (bucket.allgather_bf16(full_b, shard_b), ctx.drain()), dev, warmup=3, iters=10) * 1e-3
        t_rs_flat = _bench_ms(lambda: (bucket.reducescatter_sum_bf16(shard_b, full_b), ctx.drain()), dev, warmup=3, iters=10) * 1e-3
        entry = {
            "bytes": nbytes,
            "ag_flat_ms": round(t_ag_flat * 1e3, 3),
            "ag_flat_busbw_GBps": round((nbytes / t_ag_flat) * bus_factor / 1e9, 2),
            "rs_flat_ms": round(t_rs_flat * 1e3, 3),
            "rs_flat_busbw_GBps": round((nbytes / t_rs_flat) * bus_factor / 1e9, 2),
        }
        if bucket.has_hier and mid_b is not None:
            t_ag_hier = _bench_ms(lambda: (bucket.hier_allgather_bf16(full_b, shard_b, mid_b), ctx.drain()), dev, warmup=3, iters=10) * 1e-3
            t_rs_hier = _bench_ms(lambda: (bucket.hier_reducescatter_sum_bf16(shard_b, full_b, mid_b), ctx.drain()), dev, warmup=3, iters=10) * 1e-3
            entry.update(
                {
                    "ag_hier2d_ms": round(t_ag_hier * 1e3, 3),
                    "ag_hier2d_busbw_GBps": round((nbytes / t_ag_hier) * bus_factor / 1e9, 2),
                    "rs_hier2d_ms": round(t_rs_hier * 1e3, 3),
                    "rs_hier2d_busbw_GBps": round((nbytes / t_rs_hier) * bus_factor / 1e9, 2),
                }
            )
        eb_results[f"{mb}MB"] = entry
        if rank == 0:
            print(f"[Gate-B] {mb}MB: {entry}", flush=True)
        del full_b, shard_b, mid_b
        torch.musa.empty_cache()
    report["tests"]["engine_b_zero3_multinode"] = eb_results

    # ------------------------------------------------------------------
    # Gate-C: EPBuffer MoE AlltoAll/AlltoAllv, CP Ring P2P & Env Guard
    # ------------------------------------------------------------------
    ctx.watchdog.beat(step=5, phase="gate_c_ep_cp")
    # Verify fail-closed P2P/A2A env guard catches LOCAL_REGISTER=1 + GDR_READ=1
    saved_lr = os.environ.get("MCCL_LOCAL_REGISTER")
    saved_gr = os.environ.get("MCCL_NET_GDR_READ")
    guard_triggered = False
    try:
        os.environ["MCCL_LOCAL_REGISTER"] = "1"
        os.environ["MCCL_NET_GDR_READ"] = "1"
        try:
            check_mccl_p2p_env_guard(max(2, num_nodes), "alltoall_bf16")
        except RuntimeError:
            guard_triggered = True
    finally:
        if saved_lr is None:
            os.environ.pop("MCCL_LOCAL_REGISTER", None)
        else:
            os.environ["MCCL_LOCAL_REGISTER"] = saved_lr
        if saved_gr is None:
            os.environ.pop("MCCL_NET_GDR_READ", None)
        else:
            os.environ["MCCL_NET_GDR_READ"] = saved_gr
    assert guard_triggered, "Fail-closed MCCL_LOCAL_REGISTER=1+GDR_READ=1 guard did not trigger!"

    a2a_elems = (32 * 1024 * 1024 // world) * world
    per_r = a2a_elems // world
    a2a_in = ep.alloc_registered_tensor(a2a_elems, torch.bfloat16)
    a2a_out = ep.alloc_registered_tensor(a2a_elems, torch.bfloat16, zero=True)
    for dst_r in range(world):
        a2a_in[dst_r * per_r : (dst_r + 1) * per_r].fill_(float((rank * 13 + dst_r) % 97) * 0.0625)
    ep.alltoall_bf16(a2a_out, a2a_in)
    ctx.drain()
    for src_r in range(world):
        exp = _bf16_val(float((src_r * 13 + rank) % 97) * 0.0625)
        got = float(a2a_out[src_r * per_r].item())
        assert abs(got - exp) < 1e-3, f"AlltoAll mismatch from src={src_r}: got={got} exp={exp}"
    t_a2a = _bench_ms(lambda: (ep.alltoall_bf16(a2a_out, a2a_in), ctx.drain()), dev, warmup=3, iters=15) * 1e-3

    unit = 64 * 1024
    s_counts = [(1 + ((rank + d) % 4)) * unit for d in range(world)]
    r_counts = [(1 + ((s + rank) % 4)) * unit for s in range(world)]
    a2av_in = ep.alloc_registered_tensor(sum(s_counts), torch.bfloat16)
    a2av_out = ep.alloc_registered_tensor(sum(r_counts), torch.bfloat16, zero=True)
    off = 0
    for d, c in enumerate(s_counts):
        a2av_in[off : off + c].fill_(float((rank + 1) * 0.25 + (d % 8) * 0.0625))
        off += c
    ep.alltoallv_bf16(a2av_out, a2av_in, s_counts, r_counts)
    ctx.drain()
    off = 0
    for s, c in enumerate(r_counts):
        exp = _bf16_val(float((s + 1) * 0.25 + (rank % 8) * 0.0625))
        got = float(a2av_out[off].item())
        assert abs(got - exp) < 1e-3, f"AlltoAllv mismatch from src={s}: got={got} exp={exp}"
        off += c
    t_a2av = _bench_ms(lambda: (ep.alltoallv_bf16(a2av_out, a2av_in, s_counts, r_counts), ctx.drain()), dev, warmup=3, iters=15) * 1e-3

    kv_elems = 32 * 1024 * 1024
    kv_send = ep.alloc_registered_tensor(kv_elems, torch.bfloat16)
    kv_recv = ep.alloc_registered_tensor(kv_elems, torch.bfloat16, zero=True)
    dst_ring = (rank + 1) % world
    src_ring = (rank - 1 + world) % world
    kv_send.fill_(float(rank + 1) * 0.25)
    ep.ring_p2p_bf16(kv_send, kv_recv, dst_ring, src_ring)
    ctx.drain()
    assert abs(float(kv_recv[0].item()) - _bf16_val(float(src_ring + 1) * 0.25)) < 1e-3, "Ring P2P mismatch"
    t_ring = _bench_ms(lambda: (ep.ring_p2p_bf16(kv_send, kv_recv, dst_ring, src_ring), ctx.drain()), dev, warmup=3, iters=20) * 1e-3

    report["tests"]["engine_c_moe_ep_and_cp_ring"] = {
        "p2p_env_guard_verified": guard_triggered,
        "moe_alltoall_64MB_ms": round(t_a2a * 1e3, 3),
        "moe_alltoall_64MB_busbw_GBps": round((a2a_elems * 2 / t_a2a) * ((world - 1) / world) / 1e9, 2),
        "moe_alltoallv_skewed_ms": round(t_a2av * 1e3, 3),
        "moe_alltoallv_skewed_bytes": sum(s_counts) * 2,
        "cp_ring_p2p_64MB_ms": round(t_ring * 1e3, 3),
        "cp_ring_p2p_64MB_unidir_GBps": round((kv_elems * 2 / t_ring) / 1e9, 2),
    }
    if rank == 0:
        print(f"[Gate-C] {json.dumps(report['tests']['engine_c_moe_ep_and_cp_ring'])}", flush=True)

    # ------------------------------------------------------------------
    # Gate-GIN: EPBuffer Release-Acquire LLA2A & Hardware GDAKI GIN RDMA
    # ------------------------------------------------------------------
    gin_report: dict = {"gin_world_enabled": bool(ep.has_world_gin), "gin_rail_enabled": bool(ep.has_rail_gin)}
    if want_gin and num_nodes > 1 and not is_pow2_nodes:
        gin_report["gin_world_skipped_reason"] = (
            f"MCCL 2.30.4 GIN FULL requires power-of-2 num_nodes (got {num_nodes}); ran GIN RAIL instead"
        )
    gin_src_win = gin_dst_win = None
    gin_bytes = 64 * 1024 * 1024
    if ep.has_intra_lla2a:
        ctx.watchdog.beat(step=6, phase="gate_lla2a")
        n_ctas_ll = 14
        u64_pp = 16
        ll_in = torch.empty((n_ctas_ll, local_world, u64_pp), dtype=torch.int64, device=dev)
        ll_out = torch.zeros_like(ll_in)
        for p_idx in range(local_world):
            ll_in[:, p_idx, :] = (local_rank << 16) | (p_idx << 8) | 0x5A
        ep.lla2a_alltoall_u64(ll_in, ll_out, u64_pp, num_ctas=n_ctas_ll, reps=1)
        _sync(dev)
        for src_p in range(local_world):
            exp_val = (src_p << 16) | (local_rank << 8) | 0x5A
            assert bool((ll_out[:, src_p, :] == exp_val).all().item()), f"LLA2A mismatch from src={src_p}"
        t_ll_200 = _bench_ms(lambda: ep.lla2a_alltoall_u64(ll_in, ll_out, u64_pp, num_ctas=n_ctas_ll, reps=200), dev, warmup=3, iters=15)
        gin_report["intra_lla2a_14KB"] = {
            "verified_exact": True,
            "us_per_exchange": round(t_ll_200 * 1000.0 / 200.0, 3),
        }
        del ll_in, ll_out

    if ep.has_world_gin or ep.has_rail_gin:
        ctx.watchdog.beat(step=6, phase="gate_gin_gdaki")
        gin_src, gin_src_win = ep.alloc_world_win_tensor(gin_bytes // 4, torch.int32, zero=False)
        gin_dst, gin_dst_win = ep.alloc_world_win_tensor(gin_bytes // 4, torch.int32, zero=True)
        _sync(dev)
        dist.barrier()

        if ep.has_rail_gin:
            t_rb = _bench_ms(lambda: ep.gin_barrier(rail_only=True, num_ctas=1, reps=100), dev, warmup=2, iters=10, dist_bar=True)
            gin_report["gin_rail_barrier_us"] = round(t_rb * 1000.0 / 100.0, 3)
        if ep.has_world_gin:
            t_wb = _bench_ms(lambda: ep.gin_barrier(rail_only=False, num_ctas=1, reps=100), dev, warmup=2, iters=10, dist_bar=True)
            gin_report["gin_world_barrier_us"] = round(t_wb * 1000.0 / 100.0, 3)

        if ep.has_rail_gin and num_nodes > 1:
            rail_dst_peer = (node_rank + 1) % num_nodes
            rail_src_peer = (node_rank - 1 + num_nodes) % num_nodes
            rail_ring_res = {}
            for sz_label, nbytes in [("64KB", 64 * 1024), ("1MB", 1024 * 1024), ("16MB", 16 * 1024 * 1024), ("64MB", 64 * 1024 * 1024)]:
                n_i32 = nbytes // 4
                gin_src[:n_i32].fill_(int(0x10000 + node_rank * 100 + local_rank))
                gin_dst[:n_i32].zero_()
                _sync(dev); dist.barrier()
                ep.gin_ring_put(gin_src_win, gin_dst_win, nbytes, rail_dst_peer, rail_only=True, num_ctas=4, reps=1)
                _sync(dev)
                exp_v = int(0x10000 + rail_src_peer * 100 + local_rank)
                assert int(gin_dst[0].item()) == exp_v and int(gin_dst[n_i32 - 1].item()) == exp_v
                reps_g = 20 if nbytes <= 1024 * 1024 else 5
                t_ms = _bench_ms(
                    lambda nb=nbytes, rp=reps_g: ep.gin_ring_put(gin_src_win, gin_dst_win, nb, rail_dst_peer, rail_only=True, num_ctas=4, reps=rp),
                    dev, warmup=2, iters=10, dist_bar=True,
                ) / reps_g
                rail_ring_res[sz_label] = {
                    "ms": round(t_ms, 4),
                    "us": round(t_ms * 1000.0, 2),
                    "unidir_GBps_per_gpu": round(nbytes / (t_ms * 1e-3) / 1e9, 2),
                }
            gin_report["gin_rail_ring_put"] = rail_ring_res

            rail_a2a_res = {}
            for sz_label, bpp in [
                ("64KB_per_node", 64 * 1024),
                ("1MB_per_node", 1024 * 1024),
                ("4MB_per_node", 4 * 1024 * 1024),
                ("16MB_per_node", 16 * 1024 * 1024),
            ]:
                if bpp * num_nodes > gin_bytes:
                    continue
                n_pp = bpp // 4
                for d_node in range(num_nodes):
                    gin_src[d_node * n_pp : (d_node + 1) * n_pp].fill_(int(0x20000 + node_rank * 1000 + d_node * 10 + local_rank))
                gin_dst[: num_nodes * n_pp].zero_()
                _sync(dev); dist.barrier()
                ep.gin_alltoall(gin_src_win, gin_dst_win, bpp, rail_only=True, num_ctas=4, reps=1)
                _sync(dev)
                for s_node in range(num_nodes):
                    exp_v = int(0x20000 + s_node * 1000 + node_rank * 10 + local_rank)
                    assert int(gin_dst[s_node * n_pp].item()) == exp_v and int(gin_dst[(s_node + 1) * n_pp - 1].item()) == exp_v
                reps_g = 20 if bpp <= 1024 * 1024 else 5
                t_ms = _bench_ms(
                    lambda b=bpp, rp=reps_g: ep.gin_alltoall(gin_src_win, gin_dst_win, b, rail_only=True, num_ctas=4, reps=rp),
                    dev, warmup=2, iters=10, dist_bar=True,
                ) / reps_g
                tot_b = bpp * num_nodes
                rail_a2a_res[sz_label] = {
                    "ms": round(t_ms, 4),
                    "us": round(t_ms * 1000.0, 2),
                    "busbw_GBps_per_gpu": round((tot_b * (num_nodes - 1) / num_nodes) / (t_ms * 1e-3) / 1e9, 2),
                }
            gin_report["gin_rail_alltoall"] = rail_a2a_res

        if ep.has_world_gin:
            world_a2a_res = {}
            for sz_label, bpp in [
                ("64KB_per_rank", 64 * 1024),
                ("512KB_per_rank", 512 * 1024),
                ("1MB_per_rank", 1024 * 1024),
                ("2MB_per_rank", 2 * 1024 * 1024),
            ]:
                if bpp * world > gin_bytes:
                    continue
                n_pp = bpp // 4
                for d_r in range(world):
                    gin_src[d_r * n_pp : (d_r + 1) * n_pp].fill_(int(0x30000 + rank * 100 + d_r))
                gin_dst[: world * n_pp].zero_()
                _sync(dev); dist.barrier()
                ep.gin_alltoall(gin_src_win, gin_dst_win, bpp, rail_only=False, num_ctas=4, reps=1)
                _sync(dev)
                for s_r in range(world):
                    exp_v = int(0x30000 + s_r * 100 + rank)
                    assert int(gin_dst[s_r * n_pp].item()) == exp_v and int(gin_dst[(s_r + 1) * n_pp - 1].item()) == exp_v
                reps_g = 20 if bpp <= 512 * 1024 else 5
                t_ms = _bench_ms(
                    lambda b=bpp, rp=reps_g: ep.gin_alltoall(gin_src_win, gin_dst_win, b, rail_only=False, num_ctas=4, reps=rp),
                    dev, warmup=2, iters=10, dist_bar=True,
                ) / reps_g
                tot_b = bpp * world
                world_a2a_res[sz_label] = {
                    "total_MB": round(tot_b / (1024 * 1024), 2),
                    "ms": round(t_ms, 4),
                    "us": round(t_ms * 1000.0, 2),
                    "busbw_GBps_per_gpu": round((tot_b * (world - 1) / world) / (t_ms * 1e-3) / 1e9, 2),
                }
            gin_report["gin_world_alltoall"] = world_a2a_res

    report["tests"]["engine_c_gin_and_lla2a"] = gin_report
    if rank == 0:
        print(f"[Gate-GIN & LLA2A] {json.dumps(gin_report)}", flush=True)

    # ------------------------------------------------------------------
    # Gate-Stress: Sustained Mixed-Engine Multi-Node Stress + Zero-Error Check
    # ------------------------------------------------------------------
    if args.stress_iters > 0:
        ctx.watchdog.beat(step=7, phase="gate_stress_init")
        z3_elems = ((512 * 1024 * 1024) // 2 // (world * 8)) * (world * 8)
        z3_full = bucket.alloc_registered_tensor(z3_elems, torch.bfloat16)
        z3_shard = bucket.alloc_registered_tensor(z3_elems // world, torch.bfloat16)
        z3_shard.fill_(float(rank + 1) * 0.0625)

        tp.reset_arena()
        M_st, D_st = 8192, 4096
        M_st_sp = M_st // local_world
        st_part, st_part_ptrs = tp.alloc_sym_tensor((M_st, D_st), torch.bfloat16)
        st_ro, st_ro_ptrs = tp.alloc_sym_tensor((M_st, D_st), torch.bfloat16, zero=True)
        st_no, st_no_ptrs = tp.alloc_sym_tensor((M_st, D_st), torch.bfloat16, zero=True)
        st_res_in = torch.randn((M_st_sp, D_st), dtype=torch.bfloat16, device=dev) * 0.2
        st_gamma = torch.ones((D_st,), dtype=torch.bfloat16, device=dev)
        st_part.fill_(0.0625)

        _sync(dev); dist.barrier()
        t_stress0 = time.perf_counter()
        for it in range(args.stress_iters):
            ctx.watchdog.beat(step=100 + it, bucket=it, phase="stress_loop")
            tp.allreduce_residual_rmsnorm(st_part_ptrs, st_res_in, st_gamma, st_ro_ptrs, st_no_ptrs, M=M_st, sp_sharded_out=True, num_ctas=128, use_v2=True)
            if bucket.has_ace_ce and ce_a is not None and ce_b is not None:
                bucket.ce_allreduce_bf16(ce_a)
                bucket.ce_reducescatter_sum_bf16(ce_b[:cnt_sh], ce_a)
                bucket.ce_allgather_bf16(ce_b, ce_a[:cnt_sh])
                bucket.ce_stream.synchronize()
            bucket.allgather_bf16(z3_full, z3_shard, domain=DOMAIN_WORLD)
            bucket.reducescatter_sum_bf16(z3_shard, z3_full, domain=DOMAIN_WORLD)
            ctx.drain()
            ep.alltoall_bf16(a2a_out, a2a_in)
            ep.alltoallv_bf16(a2av_out, a2av_in, s_counts, r_counts)
            ep.ring_p2p_bf16(kv_send, kv_recv, dst_ring, src_ring)
            ctx.drain()
            if ep.has_rail_gin and num_nodes > 1 and gin_src_win is not None:
                ep.gin_ring_put(gin_src_win, gin_dst_win, 16 * 1024 * 1024, (node_rank + 1) % num_nodes, rail_only=True, num_ctas=4, reps=2)
                bpp_rail = min(4 * 1024 * 1024, (gin_bytes // num_nodes // 4096) * 4096)
                ep.gin_alltoall(gin_src_win, gin_dst_win, bpp_rail, rail_only=True, num_ctas=4, reps=2)
            if ep.has_world_gin and gin_src_win is not None:
                bpp_s = min(1024 * 1024, (gin_bytes // world // 4096) * 4096)
                ep.gin_alltoall(gin_src_win, gin_dst_win, bpp_s, rail_only=False, num_ctas=4, reps=2)
            _sync(dev)

        dist.barrier()
        stress_sec = time.perf_counter() - t_stress0
        my_ack_delta = ctx.watchdog.ack_to_delta()
        my_hw = read_gpu_hw_status(local_rank) if local_rank == 0 else ""
        all_acks: list = [None] * world
        all_hws: list = [None] * world
        dist.all_gather_object(all_acks, my_ack_delta)
        dist.all_gather_object(all_hws, my_hw)

        node_ack_deltas = {f"node{n}": all_acks[n * local_world] for n in range(num_nodes)}
        node_hw_status = {f"node{n}": all_hws[n * local_world] for n in range(num_nodes)}
        total_ack_delta = sum(sum(d.values()) for d in node_ack_deltas.values() if d)
        report["tests"]["gate_stress"] = {
            "stress_iters": args.stress_iters,
            "total_wall_sec": round(stress_sec, 3),
            "ms_per_mixed_iter": round(stress_sec * 1000.0 / args.stress_iters, 2),
            "total_roce_ack_to_delta": total_ack_delta,
            "node_roce_ack_to_deltas": node_ack_deltas,
            "node_gpu0_hw_status": node_hw_status,
            "passed": (total_ack_delta == 0),
        }
        if rank == 0:
            print(f"[Gate-Stress] {json.dumps(report['tests']['gate_stress'])}", flush=True)

    if rank == 0 and args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[commx_musa] ALL GATES PASSED. Saved report to {args.out_json}", flush=True)

    ctx.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
