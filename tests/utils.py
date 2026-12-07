"""Shared distributed setup and timing helpers for commx_musa tests."""
from __future__ import annotations

import os
import statistics
import time

import torch
import torch_musa  # noqa: F401
import torch.distributed as dist


def init_dist() -> tuple[int, int, int, int, torch.device, torch.musa.Stream]:
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", str(min(world, 8))))
    torch.musa.set_device(local_rank)
    dev = torch.device(f"musa:{local_rank}")
    if not dist.is_initialized():
        dist.init_process_group(backend="mccl", rank=rank, world_size=world)
    work_stream = torch.musa.Stream(dev)
    torch.musa.set_stream(work_stream)
    return rank, world, local_rank, local_world, dev, work_stream


def cleanup_dist() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def bench_ms(fn, dev: torch.device, *, warmup: int = 5, iters: int = 20, dist_bar: bool = False) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize(dev)
    if dist_bar and dist.is_initialized():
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


def bench_wall_ms(fn, dev: torch.device, *, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize(dev)
    if dist.is_initialized():
        dist.barrier()
    ts: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return statistics.median(ts)
