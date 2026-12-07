"""Engine C: EPBuffer — MoE Expert Parallelism, CP Ring-Attn P2P, Release-Acquire LLA2A & GDAKI GIN RDMA."""
from __future__ import annotations

import ctypes
from typing import Any

import torch
import torch.distributed as dist

from ..comm.handle import (
    DOMAIN_INTRA,
    DOMAIN_RAIL,
    DOMAIN_WORLD,
    CommXContext,
    stream_ptr,
)
from ..utils.env import check_mccl_p2p_env_guard
from .base import BufferBase


class EPBuffer(BufferBase):
    """Expert Parallelism (MoE) & Context Parallelism (Ring-Attn) communication buffer.

    Combines host-initiated MCCL collectives with device-side zero-CPU-launch kernels:
      - ``alltoall_bf16``, ``alltoallv_bf16`` (grouped Send/Recv for skewed token routing),
        ``ring_p2p_bf16`` (double-buffered KV relay) — all fail-closed against the unsafe
        ``MCCL_LOCAL_REGISTER=1 + MCCL_NET_GDR_READ=1`` proxy SIGSEGV combination
      - ``lla2a_alltoall_u64``: Release-Acquire intra-node 8-GPU sub-10 us All-to-All
      - ``gin_barrier``, ``gin_ring_put``, ``gin_alltoall``: Hardware GDAKI multi-node RDMA
        directly from MP31 GPU kernels over 8x400G RoCEv2
    """

    def __init__(
        self,
        ctx: CommXContext | None = None,
        *,
        group: dist.ProcessGroup | None = None,
        enable_intra_lla2a: bool = False,
        lla2a_blocks: int = 14,
        lla2a_slots: int = 512,
        enable_world_gin: bool = False,
        enable_rail_gin: bool = False,
        gin_contexts: int = 4,
        **ctx_kwargs: Any,
    ) -> None:
        if ctx is None:
            ctx_kwargs.setdefault("enable_mt2_ipc", bool(enable_intra_lla2a))
            ctx_kwargs.setdefault("enable_intra_lla2a", bool(enable_intra_lla2a))
            ctx_kwargs.setdefault("lla2a_blocks", lla2a_blocks)
            ctx_kwargs.setdefault("lla2a_slots", lla2a_slots)
            ctx_kwargs.setdefault("enable_world_gin", bool(enable_world_gin))
            ctx_kwargs.setdefault("enable_rail_gin", bool(enable_rail_gin))
            ctx_kwargs.setdefault("gin_contexts", gin_contexts)
            super().__init__(None, group=group, **ctx_kwargs)
        else:
            super().__init__(ctx)
            if enable_intra_lla2a:
                self.ctx.ensure_mt2_ipc(
                    enable_intra_lla2a=True,
                    lla2a_blocks=lla2a_blocks,
                    lla2a_slots=lla2a_slots,
                )
            if enable_world_gin or enable_rail_gin:
                self.ctx.ensure_gin(
                    enable_world_gin=enable_world_gin,
                    enable_rail_gin=enable_rail_gin,
                    gin_contexts=gin_contexts,
                )

    @property
    def has_intra_lla2a(self) -> bool:
        return self.ctx.has_intra_lla2a

    @property
    def has_world_gin(self) -> bool:
        return self.ctx.has_world_gin

    @property
    def has_rail_gin(self) -> bool:
        return self.ctx.has_rail_gin

    def alloc_world_win_tensor(
        self,
        shape: tuple[int, ...] | int,
        dtype: torch.dtype,
        *,
        zero: bool = False,
    ) -> tuple[torch.Tensor, ctypes.c_void_p]:
        return self.ctx.pool.alloc_window_tensor(shape, dtype, zero=zero, domain=DOMAIN_WORLD)

    # ---- Host-Initiated MoE EP / CP Ring Collectives ----
    def alltoall_bf16(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        *,
        domain: int = DOMAIN_WORLD,
        paced: bool = True,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        check_mccl_p2p_env_guard(self.num_nodes, "alltoall_bf16")
        assert dst.dtype == torch.bfloat16 and src.dtype == torch.bfloat16
        assert dst.is_contiguous() and src.is_contiguous()
        nranks = self.local_world if domain == DOMAIN_INTRA else (self.num_nodes if domain == DOMAIN_RAIL else self.world)
        assert src.numel() % nranks == 0 and dst.numel() == src.numel()
        st = self.ctx.pacer.active_stream(stream)
        if paced:
            self.ctx.pacer.before_issue(watchdog=self.ctx.watchdog, phase="alltoall_bf16")
        rc = int(
            self.ctx.lib.commx_alltoall_bf16(
                self.ctx.handle,
                domain,
                src.data_ptr(),
                dst.data_ptr(),
                src.numel() // nranks,
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"commx_alltoall_bf16 failed rc={rc}")
        if paced:
            self.ctx.pacer.after_issue(st, watchdog=self.ctx.watchdog, phase="alltoall_bf16")

    def alltoallv_bf16(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        send_counts: list[int],
        recv_counts: list[int],
        *,
        domain: int = DOMAIN_WORLD,
        paced: bool = True,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        check_mccl_p2p_env_guard(self.num_nodes, "alltoallv_bf16")
        assert dst.dtype == torch.bfloat16 and src.dtype == torch.bfloat16
        assert dst.is_contiguous() and src.is_contiguous()
        nranks = len(send_counts)
        assert len(recv_counts) == nranks
        sdispls, rdispls = [], []
        so, ro = 0, 0
        for sc, rc_i in zip(send_counts, recv_counts):
            sdispls.append(so)
            so += int(sc)
            rdispls.append(ro)
            ro += int(rc_i)
        sc_c = (ctypes.c_int64 * nranks)(*send_counts)
        sd_c = (ctypes.c_int64 * nranks)(*sdispls)
        rc_c = (ctypes.c_int64 * nranks)(*recv_counts)
        rd_c = (ctypes.c_int64 * nranks)(*rdispls)
        st = self.ctx.pacer.active_stream(stream)
        if paced:
            self.ctx.pacer.before_issue(watchdog=self.ctx.watchdog, phase="alltoallv_bf16")
        rc = int(
            self.ctx.lib.commx_alltoallv_bf16(
                self.ctx.handle,
                domain,
                src.data_ptr(),
                sc_c,
                sd_c,
                dst.data_ptr(),
                rc_c,
                rd_c,
                nranks,
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"commx_alltoallv_bf16 failed rc={rc}")
        if paced:
            self.ctx.pacer.after_issue(st, watchdog=self.ctx.watchdog, phase="alltoallv_bf16")

    def ring_p2p_bf16(
        self,
        send_buf: torch.Tensor,
        recv_buf: torch.Tensor,
        dst_rank: int,
        src_rank: int,
        *,
        domain: int = DOMAIN_WORLD,
        paced: bool = True,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        check_mccl_p2p_env_guard(self.num_nodes, "ring_p2p_bf16")
        assert send_buf.dtype == torch.bfloat16 and recv_buf.dtype == torch.bfloat16
        assert send_buf.is_contiguous() and recv_buf.is_contiguous()
        st = self.ctx.pacer.active_stream(stream)
        if paced:
            self.ctx.pacer.before_issue(watchdog=self.ctx.watchdog, phase="ring_p2p_bf16")
        rc = int(
            self.ctx.lib.commx_ring_p2p_bf16(
                self.ctx.handle,
                domain,
                send_buf.data_ptr(),
                send_buf.numel(),
                int(dst_rank),
                recv_buf.data_ptr(),
                recv_buf.numel(),
                int(src_rank),
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"commx_ring_p2p_bf16 failed rc={rc}")
        if paced:
            self.ctx.pacer.after_issue(st, watchdog=self.ctx.watchdog, phase="ring_p2p_bf16")

    # ---- Device-Side Intra-Node LLA2A & Multi-Node GDAKI GIN RDMA ----
    def lla2a_alltoall_u64(
        self,
        send_buf: torch.Tensor,
        recv_buf: torch.Tensor,
        u64_per_peer: int,
        *,
        num_ctas: int = 14,
        reps: int = 1,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        assert self.ctx.has_intra_lla2a, "LLA2A not enabled (pass enable_intra_lla2a=True)"
        st = self.ctx.pacer.active_stream(stream)
        rc = int(
            self.ctx.lib.commx_launch_lla2a_alltoall_u64(
                self.ctx.handle,
                send_buf.data_ptr(),
                recv_buf.data_ptr(),
                int(u64_per_peer),
                int(num_ctas),
                int(reps),
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"lla2a_alltoall_u64 failed rc={rc}")

    def gin_barrier(
        self,
        *,
        rail_only: bool = False,
        num_ctas: int = 1,
        reps: int = 1,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        st = self.ctx.pacer.active_stream(stream)
        rc = int(
            self.ctx.lib.commx_launch_gin_barrier(
                self.ctx.handle,
                1 if rail_only else 0,
                int(num_ctas),
                int(reps),
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"gin_barrier(rail_only={rail_only}) failed rc={rc}")

    def gin_ring_put(
        self,
        src_win: ctypes.c_void_p,
        dst_win: ctypes.c_void_p,
        total_bytes: int,
        dst_peer: int,
        *,
        rail_only: bool = False,
        num_ctas: int = 4,
        reps: int = 1,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        st = self.ctx.pacer.active_stream(stream)
        rc = int(
            self.ctx.lib.commx_launch_gin_ring_put(
                self.ctx.handle,
                1 if rail_only else 0,
                src_win,
                dst_win,
                int(total_bytes),
                int(dst_peer),
                int(num_ctas),
                int(reps),
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"gin_ring_put(rail_only={rail_only}) failed rc={rc}")

    def gin_alltoall(
        self,
        src_win: ctypes.c_void_p,
        dst_win: ctypes.c_void_p,
        bytes_per_peer: int,
        *,
        rail_only: bool = False,
        num_ctas: int = 4,
        reps: int = 1,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        st = self.ctx.pacer.active_stream(stream)
        rc = int(
            self.ctx.lib.commx_launch_gin_alltoall(
                self.ctx.handle,
                1 if rail_only else 0,
                src_win,
                dst_win,
                int(bytes_per_peer),
                int(num_ctas),
                int(reps),
                stream_ptr(self.device, st),
            )
        )
        if rc != 0:
            raise RuntimeError(f"gin_alltoall(rail_only={rail_only}) failed rc={rc}")
