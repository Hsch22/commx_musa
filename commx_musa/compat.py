"""Unified single-object MusaCommX facade over the modular Buffer APIs.

Composes ``CommXContext`` + ``TPBuffer`` + ``BucketBuffer`` + ``EPBuffer`` with zero duplicated
kernel launch logic for callers preferring a single communicator object.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import torch

from .buffers.bucket import BucketBuffer
from .buffers.ep import EPBuffer
from .buffers.tp import TPBuffer
from .comm.handle import (
    DOMAIN_WORLD,
    CommXContext,
)


class MusaCommX:
    """Unified Multi-Node Communication Engine v2.1 (single-object facade over Buffer APIs)."""

    def __init__(
        self,
        rank: int,
        world: int,
        local_rank: int,
        device: torch.device,
        *,
        local_world: int | None = None,
        build_hier: bool = True,
        enable_mt2_ipc: bool = True,
        mt2_arena_mb: int = 8,
        enable_intra_lla2a: bool = False,
        lla2a_blocks: int = 14,
        lla2a_slots: int = 512,
        enable_ace_ce: bool | None = None,
        enable_world_gin: bool | None = None,
        enable_rail_gin: bool = False,
        gin_contexts: int = 4,
        credit_window: int | None = None,
        strict_sync: bool | None = None,
        watchdog_timeout_sec: float | None = None,
        watchdog_poll_sec: float | None = None,
        watchdog_dump_dir: str | Path | None = None,
        enable_watchdog: bool = True,
        watchdog_start_armed: bool = True,
    ) -> None:
        self.ctx = CommXContext(
            rank,
            world,
            local_rank,
            device,
            local_world=local_world,
            build_hier=build_hier,
            enable_mt2_ipc=enable_mt2_ipc,
            mt2_arena_mb=mt2_arena_mb,
            enable_intra_lla2a=enable_intra_lla2a,
            lla2a_blocks=lla2a_blocks,
            lla2a_slots=lla2a_slots,
            enable_ace_ce=enable_ace_ce,
            enable_world_gin=enable_world_gin,
            enable_rail_gin=enable_rail_gin,
            gin_contexts=gin_contexts,
            credit_window=credit_window,
            strict_sync=strict_sync,
            watchdog_timeout_sec=watchdog_timeout_sec,
            watchdog_poll_sec=watchdog_poll_sec,
            watchdog_dump_dir=watchdog_dump_dir,
            enable_watchdog=enable_watchdog,
            watchdog_start_armed=watchdog_start_armed,
        )
        self.tp = TPBuffer(ctx=self.ctx) if enable_mt2_ipc else None
        self.bucket = BucketBuffer(ctx=self.ctx)
        self.ep = EPBuffer(ctx=self.ctx)

    # ---- Attribute delegation ----
    @property
    def rank(self) -> int:
        return self.ctx.rank

    @property
    def world(self) -> int:
        return self.ctx.world

    @property
    def local_rank(self) -> int:
        return self.ctx.local_rank

    @property
    def local_world(self) -> int:
        return self.ctx.local_world

    @property
    def node_rank(self) -> int:
        return self.ctx.node_rank

    @property
    def num_nodes(self) -> int:
        return self.ctx.num_nodes

    @property
    def device(self) -> torch.device:
        return self.ctx.device

    @property
    def handle(self) -> ctypes.c_void_p | None:
        return self.ctx.handle

    @property
    def pool(self):
        return self.ctx.pool

    @property
    def pacer(self):
        return self.ctx.pacer

    @property
    def watchdog(self):
        return self.ctx.watchdog

    @property
    def has_hier(self) -> bool:
        return self.ctx.has_hier

    @property
    def has_intra_dev(self) -> bool:
        return self.ctx.has_intra_dev

    @property
    def has_intra_lla2a(self) -> bool:
        return self.ctx.has_intra_lla2a

    @property
    def has_ace_ce(self) -> bool:
        return self.ctx.has_ace_ce

    @property
    def ace_ce_enabled(self) -> int:
        return self.ctx.ace_ce_enabled

    @property
    def ce_stream(self) -> torch.musa.Stream | None:
        return self.ctx.ce_stream

    @property
    def has_world_gin(self) -> bool:
        return self.ctx.has_world_gin

    @property
    def has_rail_gin(self) -> bool:
        return self.ctx.has_rail_gin

    @property
    def gin_props(self) -> dict[str, int]:
        return self.ctx.gin_props

    # ---- Layer 1 delegation ----
    def alloc_registered_tensor(self, shape: tuple[int, ...] | int, dtype: torch.dtype, *, zero: bool = False, domain: int = DOMAIN_WORLD) -> torch.Tensor:
        return self.ctx.pool.alloc_registered_tensor(shape, dtype, zero=zero, domain=domain)

    def alloc_ce_tensor(self, shape: tuple[int, ...] | int, dtype: torch.dtype, *, zero: bool = False) -> tuple[torch.Tensor, ctypes.c_void_p]:
        return self.bucket.alloc_ce_tensor(shape, dtype, zero=zero)

    def alloc_world_win_tensor(self, shape: tuple[int, ...] | int, dtype: torch.dtype, *, zero: bool = False) -> tuple[torch.Tensor, ctypes.c_void_p]:
        return self.ep.alloc_world_win_tensor(shape, dtype, zero=zero)

    def register_tensor(self, t: torch.Tensor, *, domain: int = DOMAIN_WORLD) -> None:
        self.ctx.pool.register_tensor(t, domain=domain)

    def alloc_sym_tensor(self, shape: tuple[int, ...] | int, dtype: torch.dtype, *, zero: bool = False) -> tuple[torch.Tensor, Any]:
        return self.ctx.pool.alloc_sym_tensor(shape, dtype, zero=zero)

    def reset_sym_arena(self) -> None:
        self.ctx.pool.reset_sym_arena()

    def probe_symmetric_window(self, tensor: torch.Tensor, domain: int = DOMAIN_WORLD) -> dict[str, int]:
        return self.ctx.probe_symmetric_window(tensor, domain=domain)

    # ---- Watchdog polymorphic helpers ----
    def start_watchdog(self, *, timeout_sec: float | None = None, dump_dir: str | Path | None = None) -> None:
        if timeout_sec is not None:
            self.ctx.watchdog.timeout_sec = float(timeout_sec)
        if dump_dir is not None:
            self.ctx.watchdog.dump_dir = Path(dump_dir)
        if self.world > 1:
            self.ctx.watchdog.start(armed=False)

    def arm_watchdog(
        self,
        *,
        step: int | None = None,
        mb: int | None = None,
        stage: str | None = None,
        horizon: str | None = None,
        pf: str | None = None,
        phase: str | None = None,
        **_kw: Any,
    ) -> None:
        tag = phase or "armed"
        if stage or horizon or pf:
            parts = "/".join(x for x in (stage, horizon, pf) if x)
            tag = f"{tag}({parts})"
        self.ctx.watchdog.beat(step=step, microbatch=mb, phase=tag)
        self.ctx.watchdog.arm(True)

    def touch_watchdog(
        self,
        *,
        step: int | None = None,
        mb: int | None = None,
        bucket: int | None = None,
        phase: str | None = None,
        **_kw: Any,
    ) -> None:
        self.ctx.watchdog.beat(step=step, microbatch=mb, bucket=bucket, phase=phase)

    def disarm_watchdog(self, reason: str = "") -> None:
        if reason:
            self.ctx.watchdog.beat(phase=f"disarmed:{reason}")
        self.ctx.watchdog.disarm()

    def set_step_context(
        self,
        *,
        step: int | None = None,
        microbatch: int | None = None,
        bucket: int | None = None,
        phase: str | None = None,
    ) -> None:
        self.ctx.watchdog.beat(step=step, microbatch=microbatch, bucket=bucket, phase=phase)

    # ---- Engine A delegation ----
    def mt2_reducescatter_bf16_accum(self, *args: Any, **kwargs: Any) -> None:
        assert self.tp is not None, "MT2 IPC not enabled (pass enable_mt2_ipc=True)"
        self.tp.reducescatter_bf16_accum(*args, **kwargs)

    def mt2_allgather_fp32_to_bf16(self, *args: Any, **kwargs: Any) -> None:
        assert self.tp is not None, "MT2 IPC not enabled (pass enable_mt2_ipc=True)"
        self.tp.allgather_fp32_to_bf16(*args, **kwargs)

    def mt2_allreduce_residual_rmsnorm(self, *args: Any, **kwargs: Any) -> None:
        assert self.tp is not None, "MT2 IPC not enabled (pass enable_mt2_ipc=True)"
        self.tp.allreduce_residual_rmsnorm(*args, **kwargs)

    # ---- Engine A-CE delegation ----
    def ce_allreduce_bf16(self, *args: Any, **kwargs: Any) -> None:
        self.bucket.ce_allreduce_bf16(*args, **kwargs)

    def ce_reducescatter_sum_bf16(self, *args: Any, **kwargs: Any) -> None:
        self.bucket.ce_reducescatter_sum_bf16(*args, **kwargs)

    def ce_allgather_bf16(self, *args: Any, **kwargs: Any) -> None:
        self.bucket.ce_allgather_bf16(*args, **kwargs)

    # ---- Engine B delegation ----
    def allgather_bf16(self, *args: Any, **kwargs: Any) -> None:
        self.bucket.allgather_bf16(*args, **kwargs)

    def reducescatter_sum_bf16(self, *args: Any, **kwargs: Any) -> None:
        self.bucket.reducescatter_sum_bf16(*args, **kwargs)

    def hier_reducescatter_sum_bf16(self, *args: Any, **kwargs: Any) -> None:
        self.bucket.hier_reducescatter_sum_bf16(*args, **kwargs)

    def hier_allgather_bf16(self, *args: Any, **kwargs: Any) -> None:
        self.bucket.hier_allgather_bf16(*args, **kwargs)

    def broadcast_bf16(self, *args: Any, **kwargs: Any) -> None:
        self.bucket.broadcast_bf16(*args, **kwargs)

    def allreduce_bf16(self, *args: Any, **kwargs: Any) -> None:
        self.bucket.allreduce_bf16(*args, **kwargs)

    def allreduce_f32(self, *args: Any, **kwargs: Any) -> None:
        self.bucket.allreduce_f32(*args, **kwargs)

    def allreduce_f64(self, *args: Any, **kwargs: Any) -> None:
        self.bucket.allreduce_f64(*args, **kwargs)

    # ---- Engine C & C-Device delegation ----
    def alltoall_bf16(self, *args: Any, **kwargs: Any) -> None:
        self.ep.alltoall_bf16(*args, **kwargs)

    def alltoallv_bf16(self, *args: Any, **kwargs: Any) -> None:
        self.ep.alltoallv_bf16(*args, **kwargs)

    def ring_p2p_bf16(self, *args: Any, **kwargs: Any) -> None:
        self.ep.ring_p2p_bf16(*args, **kwargs)

    def lla2a_alltoall_u64(self, *args: Any, **kwargs: Any) -> None:
        self.ep.lla2a_alltoall_u64(*args, **kwargs)

    def gin_barrier(self, *args: Any, **kwargs: Any) -> None:
        self.ep.gin_barrier(*args, **kwargs)

    def gin_ring_put(self, *args: Any, **kwargs: Any) -> None:
        self.ep.gin_ring_put(*args, **kwargs)

    def gin_alltoall(self, *args: Any, **kwargs: Any) -> None:
        self.ep.gin_alltoall(*args, **kwargs)

    def drain(self) -> None:
        self.ctx.drain()

    def close(self) -> None:
        self.ctx.close()

    def __enter__(self) -> MusaCommX:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
