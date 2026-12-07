"""Engine C unit test: EPBuffer AlltoAll, skewed AlltoAllv, CP Ring P2P & fail-closed env guard."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commx_musa import EPBuffer, check_mccl_p2p_env_guard
from utils import bench_ms, cleanup_dist, init_dist


def main() -> None:
    rank, world, local_rank, local_world, dev, _ = init_dist()

    # Verify fail-closed guard against MCCL_LOCAL_REGISTER=1 + MCCL_NET_GDR_READ=1
    saved = (os.environ.get("MCCL_LOCAL_REGISTER"), os.environ.get("MCCL_NET_GDR_READ"))
    tripped = False
    try:
        os.environ["MCCL_LOCAL_REGISTER"] = "1"
        os.environ["MCCL_NET_GDR_READ"] = "1"
        try:
            check_mccl_p2p_env_guard(2, "ring_p2p_bf16")
        except RuntimeError:
            tripped = True
    finally:
        for k, v in zip(("MCCL_LOCAL_REGISTER", "MCCL_NET_GDR_READ"), saved):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert tripped, "Fail-closed P2P env guard failed to reject LOCAL_REGISTER=1 + GDR_READ=1"

    with EPBuffer(enable_watchdog=False) as ep:
        # 1. Uniform AlltoAll
        elems = (16 * 1024 * 1024 // world) * world
        per_r = elems // world
        inp = ep.alloc_registered_tensor(elems, torch.bfloat16)
        out = ep.alloc_registered_tensor(elems, torch.bfloat16, zero=True)
        for d in range(world):
            inp[d * per_r : (d + 1) * per_r].fill_(float((rank * 13 + d) % 97) * 0.0625)
        ep.alltoall_bf16(out, inp)
        ep.drain()
        for s in range(world):
            assert abs(float(out[s * per_r].item()) - float((s * 13 + rank) % 97) * 0.0625) < 0.05
        t_a2a = bench_ms(lambda: (ep.alltoall_bf16(out, inp), ep.drain()), dev, warmup=2, iters=10)

        # 2. Skewed AlltoAllv
        unit = 32 * 1024
        sc = [(1 + ((rank + d) % 4)) * unit for d in range(world)]
        rc = [(1 + ((s + rank) % 4)) * unit for s in range(world)]
        vin = ep.alloc_registered_tensor(sum(sc), torch.bfloat16)
        vout = ep.alloc_registered_tensor(sum(rc), torch.bfloat16, zero=True)
        off = 0
        for d, c in enumerate(sc):
            vin[off : off + c].fill_(float((rank + 1) * 0.25 + (d % 8) * 0.0625))
            off += c
        ep.alltoallv_bf16(vout, vin, sc, rc)
        ep.drain()
        off = 0
        for s, c in enumerate(rc):
            assert abs(float(vout[off].item()) - float((s + 1) * 0.25 + (rank % 8) * 0.0625)) < 0.05
            off += c

        # 3. CP Ring-Attn P2P
        kv_s = ep.alloc_registered_tensor(16 * 1024 * 1024, torch.bfloat16)
        kv_r = ep.alloc_registered_tensor(16 * 1024 * 1024, torch.bfloat16, zero=True)
        dst_r, src_r = (rank + 1) % world, (rank - 1 + world) % world
        kv_s.fill_(float(rank + 1) * 0.25)
        ep.ring_p2p_bf16(kv_s, kv_r, dst_r, src_r)
        ep.drain()
        assert abs(float(kv_r[0].item()) - float(src_r + 1) * 0.25) < 0.05

        if rank == 0:
            print(f"[test_ep_and_cp_ring] PASSED ({json.dumps({'alltoall_32MB_ms': round(t_a2a, 3), 'env_guard': True})})", flush=True)

    cleanup_dist()


if __name__ == "__main__":
    main()
