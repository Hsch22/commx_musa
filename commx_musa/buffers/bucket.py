"""Engine B & Engine A-CE: BucketBuffer — Multi-Node ZeRO-3/FSDP & Zero-MP Copy Engine Collectives."""
from __future__ import annotations

import ctypes
from typing import Any

import torch
import torch.distributed as dist

from ..comm.handle import (
    DOMAIN_ACE_INTRA,
    DOMAIN_INTRA,
    DOMAIN_RAIL,
    DOMAIN_WORLD,
    CommXContext,
    stream_ptr,
)
from .base import BufferBase


class BucketBuffer(BufferBase):
    """Multi-node ZeRO-3 / FSDP bucket collective buffer and intra-node Zero-MP ACE/CE engine.

    Covers:
      - **Engine B (8x400G RoCE)**: Flat Multi-Rail Ring & Hierarchical 2D (Intra + 8-Rail Split)
        for >2 GiB ``int64_t``-safe parameter/gradient buckets (``allgather_bf16``,
        ``reducescatter_sum_bf16``, ``hier_*``, ``broadcast_bf16``, ``allreduce_{bf16,f32,f64}``)
      - **Engine A-CE (Zero-MP Copy Engine)**: Intra-node ``mcclAceCommInitRank`` collectives
        (``ce_allreduce_bf16``, ``ce_reducescatter_sum_bf16``, ``ce_allgather_bf16``) hiding
        91%-100% of collective time behind concurrent BF16 GEMM on a ``priority=-2`` stream
      - **64-bit Vectorized Helpers**: ``fp32_to_bf16_vec``, ``bf16_add_inplace_vec``, ``f32_scale_copy_vec``
    """

    def __init__(
        self,
        ctx: CommXContext | None = None,
        *,
        group: dist.ProcessGroup | None = None,
        enable_ace_ce: bool = False,
        build_hier: bool = True,
        **ctx_kwargs: Any,
    ) -> None:
        if ctx is None:
            ctx_kwargs.setdefault("enable_mt2_ipc", False)
            ctx_kwargs.setdefault("build_hier", build_hier)
            ctx_kwargs.setdefault("enable_ace_ce", enable_ace_ce)
            super().__init__(None, group=group, **ctx_kwargs)
        else:
            super().__init__(ctx)
            if enable_ace_ce:
                self.ctx.ensure_ace_ce()

    @property
    def has_hier(self) -> bool:
        return self.ctx.has_hier

    @property
    def has_ace_ce(self) -> bool:
        return self.ctx.has_ace_ce

    @property
    def ce_stream(self) -> torch.musa.Stream | None:
        return self.ctx.ce_stream

    def alloc_ce_tensor(
        self,
        shape: tuple[int, ...] | int,
        dtype: torch.dtype,
        *,
        zero: bool = False,
    ) -> tuple[torch.Tensor, ctypes.c_void_p]:
        assert self.ctx.has_ace_ce, "ACE/CE communicator not enabled (pass enable_ace_ce=True)"
        return self.ctx.pool.alloc_window_tensor(shape, dtype, zero=zero, domain=DOMAIN_ACE_INTRA)

    # ---- Engine A-CE: Zero-MP Copy Engine Collectives ----
    def ce_allreduce_bf16(
        self,
        buf: torch.Tensor,
        *,
        avg: bool = False,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        """In-place Zero-MP Copy Engine AllReduce over intra-node GPUs (buf from alloc_ce_tensor)."""
        assert self.ctx.has_ace_ce, "ACE/CE communicator not enabled"
        assert buf.dtype == torch.bfloat16 and buf.is_contiguous()
        st = self.ctx.ce_stream if stream is None else stream
        rc = int(
            self.ctx.lib.commx_allreduce_bf16(
                self.ctx.handle,
                DOMAIN_ACE_INTRA,
                buf.data_ptr(),
                buf.data_ptr(),
                buf.numel(),
                1 if avg else 0,
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"ce_allreduce_bf16 failed rc={rc}")

    def ce_reducescatter_sum_bf16(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        *,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        """Zero-MP Copy Engine ReduceScatter over intra-node GPUs (src/dst from alloc_ce_tensor)."""
        assert self.ctx.has_ace_ce, "ACE/CE communicator not enabled"
        assert dst.dtype == torch.bfloat16 and src.dtype == torch.bfloat16
        assert dst.is_contiguous() and src.is_contiguous()
        st = self.ctx.ce_stream if stream is None else stream
        rc = int(
            self.ctx.lib.commx_reducescatter_sum_bf16(
                self.ctx.handle,
                DOMAIN_ACE_INTRA,
                src.data_ptr(),
                dst.data_ptr(),
                dst.numel(),
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"ce_reducescatter_sum_bf16 failed rc={rc}")

    def ce_allgather_bf16(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        *,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        """Zero-MP Copy Engine AllGather over intra-node GPUs (src/dst from alloc_ce_tensor)."""
        assert self.ctx.has_ace_ce, "ACE/CE communicator not enabled"
        assert dst.dtype == torch.bfloat16 and src.dtype == torch.bfloat16
        assert dst.is_contiguous() and src.is_contiguous()
        st = self.ctx.ce_stream if stream is None else stream
        rc = int(
            self.ctx.lib.commx_allgather_bf16(
                self.ctx.handle,
                DOMAIN_ACE_INTRA,
                src.data_ptr(),
                dst.data_ptr(),
                src.numel(),
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"ce_allgather_bf16 failed rc={rc}")

    # ---- Engine B: Multi-Node Direct MCCL Collectives ----
    def allgather_bf16(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        *,
        domain: int = DOMAIN_WORLD,
        paced: bool = True,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        assert dst.dtype == torch.bfloat16 and src.dtype == torch.bfloat16
        assert dst.is_contiguous() and src.is_contiguous()
        if self.world <= 1:
            dst.copy_(src)
            return
        st = self.ctx.pacer.active_stream(stream)
        if paced:
            self.ctx.pacer.before_issue(watchdog=self.ctx.watchdog, phase="allgather_bf16")
        rc = int(
            self.ctx.lib.commx_allgather_bf16(
                self.ctx.handle,
                domain,
                src.data_ptr(),
                dst.data_ptr(),
                src.numel(),
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"commx_allgather_bf16 failed rc={rc}")
        if paced:
            self.ctx.pacer.after_issue(st, watchdog=self.ctx.watchdog, phase="allgather_bf16")

    def reducescatter_sum_bf16(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        *,
        domain: int = DOMAIN_WORLD,
        paced: bool = True,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        assert dst.dtype == torch.bfloat16 and src.dtype == torch.bfloat16
        assert dst.is_contiguous() and src.is_contiguous()
        if self.world <= 1:
            dst.copy_(src)
            return
        st = self.ctx.pacer.active_stream(stream)
        if paced:
            self.ctx.pacer.before_issue(watchdog=self.ctx.watchdog, phase="reducescatter_sum_bf16")
        rc = int(
            self.ctx.lib.commx_reducescatter_sum_bf16(
                self.ctx.handle,
                domain,
                src.data_ptr(),
                dst.data_ptr(),
                dst.numel(),
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"commx_reducescatter_sum_bf16 failed rc={rc}")
        if paced:
            self.ctx.pacer.after_issue(st, watchdog=self.ctx.watchdog, phase="reducescatter_sum_bf16")

    def hier_reducescatter_sum_bf16(
        self,
        dst_world_shard: torch.Tensor,
        src_full: torch.Tensor,
        mid_intra_shard: torch.Tensor,
        *,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        if not self.ctx.has_hier:
            self.reducescatter_sum_bf16(dst_world_shard, src_full, domain=DOMAIN_WORLD, stream=stream)
            return
        self.reducescatter_sum_bf16(mid_intra_shard, src_full, domain=DOMAIN_INTRA, paced=False, stream=stream)
        self.reducescatter_sum_bf16(dst_world_shard, mid_intra_shard, domain=DOMAIN_RAIL, paced=True, stream=stream)

    def hier_allgather_bf16(
        self,
        dst_full: torch.Tensor,
        src_world_shard: torch.Tensor,
        mid_intra_shard: torch.Tensor,
        *,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        if not self.ctx.has_hier:
            self.allgather_bf16(dst_full, src_world_shard, domain=DOMAIN_WORLD, stream=stream)
            return
        self.allgather_bf16(mid_intra_shard, src_world_shard, domain=DOMAIN_RAIL, paced=False, stream=stream)
        self.allgather_bf16(dst_full, mid_intra_shard, domain=DOMAIN_INTRA, paced=True, stream=stream)

    def broadcast_bf16(
        self,
        buf: torch.Tensor,
        root: int = 0,
        *,
        domain: int = DOMAIN_WORLD,
        stream: torch.musa.Stream | int | None = None,
    ) -> None:
        assert buf.dtype == torch.bfloat16 and buf.is_contiguous()
        if self.world <= 1:
            return
        st = self.ctx.pacer.active_stream(stream)
        self.ctx.pacer.before_issue(watchdog=self.ctx.watchdog, phase="broadcast_bf16")
        rc = int(
            self.ctx.lib.commx_broadcast_bf16(
                self.ctx.handle,
                domain,
                buf.data_ptr(),
                buf.numel(),
                int(root),
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"commx_broadcast_bf16 failed rc={rc}")
        self.ctx.pacer.after_issue(st, watchdog=self.ctx.watchdog, phase="broadcast_bf16")

    def allreduce_bf16(
        self,
        buf: torch.Tensor,
        *,
        avg: bool = False,
        domain: int = DOMAIN_WORLD,
        paced: bool = True,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        assert buf.dtype == torch.bfloat16 and buf.is_contiguous()
        if self.world <= 1:
            return
        st = self.ctx.pacer.active_stream(stream)
        if paced:
            self.ctx.pacer.before_issue(watchdog=self.ctx.watchdog, phase="allreduce_bf16")
        rc = int(
            self.ctx.lib.commx_allreduce_bf16(
                self.ctx.handle,
                domain,
                buf.data_ptr(),
                buf.data_ptr(),
                buf.numel(),
                1 if avg else 0,
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"commx_allreduce_bf16 failed rc={rc}")
        if paced:
            self.ctx.pacer.after_issue(st, watchdog=self.ctx.watchdog, phase="allreduce_bf16")

    def allreduce_f32(
        self,
        buf: torch.Tensor,
        *,
        avg: bool = True,
        domain: int = DOMAIN_WORLD,
        stream: torch.musa.Stream | int | None = None,
    ) -> None:
        assert buf.dtype == torch.float32 and buf.is_contiguous()
        if self.world <= 1:
            return
        st = self.ctx.pacer.active_stream(stream)
        self.ctx.pacer.before_issue(watchdog=self.ctx.watchdog, phase="allreduce_f32")
        rc = int(
            self.ctx.lib.commx_allreduce_f32(
                self.ctx.handle,
                domain,
                buf.data_ptr(),
                buf.data_ptr(),
                buf.numel(),
                1 if avg else 0,
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"commx_allreduce_f32 failed rc={rc}")
        self.ctx.pacer.after_issue(st, watchdog=self.ctx.watchdog, phase="allreduce_f32")

    def allreduce_f64(
        self,
        buf: torch.Tensor,
        *,
        avg: bool = False,
        domain: int = DOMAIN_WORLD,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        assert buf.dtype == torch.float64 and buf.is_contiguous()
        if self.world <= 1:
            return
        st = self.ctx.pacer.active_stream(stream)
        self.ctx.pacer.before_issue(watchdog=self.ctx.watchdog, phase="allreduce_f64")
        rc = int(
            self.ctx.lib.commx_allreduce_f64(
                self.ctx.handle,
                domain,
                buf.data_ptr(),
                buf.data_ptr(),
                buf.numel(),
                1 if avg else 0,
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"commx_allreduce_f64 failed rc={rc}")
        self.ctx.pacer.after_issue(st, watchdog=self.ctx.watchdog, phase="allreduce_f64")

    # ---- Vectorized 64-bit Local Helpers ----
    def fp32_to_bf16_vec(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        *,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        assert src.dtype == torch.float32 and dst.dtype == torch.bfloat16
        assert src.is_contiguous() and dst.is_contiguous() and src.numel() == dst.numel()
        st = self.ctx.pacer.active_stream(stream)
        self.ctx.lib.commx_launch_fp32_to_bf16_vec(
            src.data_ptr(), dst.data_ptr(), int(src.numel()), stream_ptr(self.device, st)
        )

    def bf16_add_inplace_vec(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        *,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        assert dst.dtype == torch.bfloat16 and src.dtype == torch.bfloat16
        assert dst.is_contiguous() and src.is_contiguous() and dst.numel() == src.numel()
        st = self.ctx.pacer.active_stream(stream)
        self.ctx.lib.commx_launch_bf16_add_inplace_vec(
            dst.data_ptr(), src.data_ptr(), int(dst.numel()), stream_ptr(self.device, st)
        )

    def f32_scale_copy_vec(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        scale: float,
        *,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        assert src.dtype == torch.float32 and dst.dtype == torch.float32
        assert src.is_contiguous() and dst.is_contiguous() and src.numel() == dst.numel()
        st = self.ctx.pacer.active_stream(stream)
        self.ctx.lib.commx_launch_f32_scale_copy_vec(
            src.data_ptr(), dst.data_ptr(), int(src.numel()), float(scale), stream_ptr(self.device, st)
        )
