"""Layer 4 fault-injection test (Gate-WD): verifies GIL-free C++ + Python watchdog detects straggler & exits rc=124.

Expected outcome:
  - Rank (world - 1) sleeps 60s before entering a collective, stalling ranks 0..(world-2).
  - Within ~timeout_sec (default 10s), ALL ranks write fsync'd forensic logs to --dump-dir
    and exit deterministically with return code 124 (zero hung jobs, zero GPU HWR).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from commx_musa import BucketBuffer
from utils import cleanup_dist, init_dist


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--timeout-sec", type=float, default=10.0)
    p.add_argument("--poll-sec", type=float, default=1.0)
    p.add_argument("--dump-dir", type=Path, default=Path("/tmp/commx_wd_dump"))
    args = p.parse_args()

    rank, world, local_rank, local_world, dev, _ = init_dist()

    with BucketBuffer(
        build_hier=True,
        enable_ace_ce=False,
        watchdog_timeout_sec=args.timeout_sec,
        watchdog_poll_sec=args.poll_sec,
        watchdog_dump_dir=args.dump_dir,
        enable_watchdog=True,
        watchdog_start_armed=True,
    ) as bucket:
        buf = bucket.alloc_registered_tensor(1024 * 1024, torch.bfloat16, zero=True)
        bucket.watchdog.beat(step=77, microbatch=1, bucket=3, phase="fault_inject_healthy")
        bucket.allreduce_bf16(buf)
        bucket.drain()
        dist.barrier()

        bucket.watchdog.beat(step=78, microbatch=0, bucket=4, phase="fault_inject_stalled_bucket")
        if rank == world - 1:
            time.sleep(60.0)
        else:
            bucket.allreduce_bf16(buf)
            bucket.drain()

    cleanup_dist()


if __name__ == "__main__":
    main()
