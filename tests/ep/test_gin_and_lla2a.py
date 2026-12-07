"""Engine C-Device unit test: Release-Acquire Intra-Node LLA2A & Hardware Multi-Node GDAKI GIN RDMA."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commx_musa import EPBuffer
from utils import bench_ms, cleanup_dist, init_dist


def main() -> None:
    rank, world, local_rank, local_world, dev, _ = init_dist()
    num_nodes = world // local_world
    node_rank = rank // local_world
    pow2_nodes = num_nodes > 0 and (num_nodes & (num_nodes - 1)) == 0

    with EPBuffer(
        enable_intra_lla2a=(local_world > 1),
        enable_world_gin=pow2_nodes,
        enable_rail_gin=(not pow2_nodes and num_nodes > 1),
        gin_contexts=4,
        enable_watchdog=False,
    ) as ep:
        res = {}

        if ep.has_intra_lla2a:
            n_ctas, u64_pp = 14, 16
            ll_in = torch.empty((n_ctas, local_world, u64_pp), dtype=torch.int64, device=dev)
            ll_out = torch.zeros_like(ll_in)
            for p_idx in range(local_world):
                ll_in[:, p_idx, :] = (local_rank << 16) | (p_idx << 8) | 0x5A
            ep.lla2a_alltoall_u64(ll_in, ll_out, u64_pp, num_ctas=n_ctas, reps=1)
            torch.musa.synchronize(dev)
            for s in range(local_world):
                assert bool((ll_out[:, s, :] == ((s << 16) | (local_rank << 8) | 0x5A)).all().item())
            t_ll = bench_ms(lambda: ep.lla2a_alltoall_u64(ll_in, ll_out, u64_pp, num_ctas=n_ctas, reps=200), dev, warmup=2, iters=10)
            res["lla2a_14KB_us"] = round(t_ll * 1000.0 / 200.0, 3)

        if ep.has_rail_gin or ep.has_world_gin:
            nbytes = 16 * 1024 * 1024
            gin_src, src_win = ep.alloc_world_win_tensor(nbytes // 4, torch.int32)
            gin_dst, dst_win = ep.alloc_world_win_tensor(nbytes // 4, torch.int32, zero=True)
            torch.musa.synchronize(dev); dist.barrier()

            if ep.has_rail_gin and num_nodes > 1:
                t_rb = bench_ms(lambda: ep.gin_barrier(rail_only=True, num_ctas=1, reps=50), dev, warmup=2, iters=6, dist_bar=True)
                res["gin_rail_barrier_us"] = round(t_rb * 1000.0 / 50.0, 3)

                dst_p = (node_rank + 1) % num_nodes
                src_p = (node_rank - 1 + num_nodes) % num_nodes
                gin_src.fill_(int(0x10000 + node_rank * 100 + local_rank))
                gin_dst.zero_()
                torch.musa.synchronize(dev); dist.barrier()
                ep.gin_ring_put(src_win, dst_win, nbytes, dst_p, rail_only=True, num_ctas=4, reps=1)
                torch.musa.synchronize(dev)
                exp_v = int(0x10000 + src_p * 100 + local_rank)
                assert int(gin_dst[0].item()) == exp_v and int(gin_dst[-1].item()) == exp_v

            if ep.has_world_gin:
                t_wb = bench_ms(lambda: ep.gin_barrier(rail_only=False, num_ctas=1, reps=50), dev, warmup=2, iters=6, dist_bar=True)
                res["gin_world_barrier_us"] = round(t_wb * 1000.0 / 50.0, 3)

                bpp = 512 * 1024
                n_pp = bpp // 4
                for d_r in range(world):
                    gin_src[d_r * n_pp : (d_r + 1) * n_pp].fill_(int(0x30000 + rank * 100 + d_r))
                gin_dst[: world * n_pp].zero_()
                torch.musa.synchronize(dev); dist.barrier()
                ep.gin_alltoall(src_win, dst_win, bpp, rail_only=False, num_ctas=4, reps=1)
                torch.musa.synchronize(dev)
                for s_r in range(world):
                    exp_v = int(0x30000 + s_r * 100 + rank)
                    assert int(gin_dst[s_r * n_pp].item()) == exp_v and int(gin_dst[(s_r + 1) * n_pp - 1].item()) == exp_v

        if rank == 0:
            print(f"[test_gin_and_lla2a] PASSED ({json.dumps(res)})", flush=True)

    cleanup_dist()


if __name__ == "__main__":
    main()
