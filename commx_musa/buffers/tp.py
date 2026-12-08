"""Engine A: TPBuffer — Intra-Node 8-GPU 14-Link MT2 Full-Mesh Pull_V2 Fused Operators."""
from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from ..comm.handle import CommXContext, stream_ptr
from .base import BufferBase


class TPBuffer(BufferBase):
    """Intra-node Tensor/Sequence Parallelism buffer over MTT S5000 14-link MT2 Full-Mesh.

    Provides Pull_V2 fused kernels built on ``mcclLsaBarrierSession<mcclCoopCta>`` (~2.3 us),
    low-register streaming peer pull loops (zero spill), 64-bank SMEM row caching, and
    112-128 CTAs (~2 CTAs/MP saturating all 60 MPs on MP31):
      - ``allreduce_residual_rmsnorm`` (TP 112 CTAs / SP 128 CTAs)
      - ``reducescatter_bf16_accum`` (128 CTAs, overwrite or accumulate)
      - ``allgather_fp32_to_bf16`` (112 CTAs + ``__stcs`` remote streaming store, bit-exact)
    """

    def __init__(
        self,
        ctx: CommXContext | None = None,
        *,
        group: dist.ProcessGroup | None = None,
        arena_mb: int = 64,
        **ctx_kwargs: Any,
    ) -> None:
        if ctx is None:
            ctx_kwargs.setdefault("enable_mt2_ipc", True)
            ctx_kwargs.setdefault("mt2_arena_mb", arena_mb)
            super().__init__(None, group=group, **ctx_kwargs)
        else:
            super().__init__(ctx)
            self.ctx.ensure_mt2_ipc(mt2_arena_mb=arena_mb)

    def alloc_sym_tensor(
        self,
        shape: tuple[int, ...] | int,
        dtype: torch.dtype,
        *,
        zero: bool = False,
    ) -> tuple[torch.Tensor, Any]:
        return self.ctx.pool.alloc_sym_tensor(shape, dtype, zero=zero)

    def reset_arena(self) -> None:
        self.ctx.pool.reset_sym_arena()

    def reducescatter_bf16_accum(
        self,
        peer_src_ptrs_c: Any,
        grad_accum: torch.Tensor,
        shard_elems: int,
        *,
        overwrite: bool = False,
        num_ctas: int = 128,
        use_v2: bool = True,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        assert self.ctx._mt2_ready, "MT2 Symmetric Window not initialized"
        st = self.ctx.pacer.active_stream(stream)
        if use_v2:
            assert self.ctx.has_intra_dev, "intra_dev_comm required for Pull_V2"
            rc = int(
                self.ctx.lib.commx_launch_mt2_reducescatter_bf16_accum_v2(
                    self.ctx.handle,
                    peer_src_ptrs_c,
                    grad_accum.data_ptr(),
                    int(shard_elems),
                    self.local_rank,
                    self.local_world,
                    1 if overwrite else 0,
                    int(num_ctas),
                    stream_ptr(self.device, st),
                )
            )
        else:
            ep_in, ep_out = self.ctx.next_mt2_epochs()
            rc = int(
                self.ctx.lib.commx_launch_mt2_reducescatter_bf16_accum(
                    peer_src_ptrs_c,
                    self.ctx._mt2_flag_ptrs_c,
                    grad_accum.data_ptr(),
                    int(shard_elems),
                    self.local_rank,
                    self.local_world,
                    1 if overwrite else 0,
                    ep_in,
                    ep_out,
                    int(num_ctas),
                    stream_ptr(self.device, st),
                )
            )
        if rc != 0:
            raise RuntimeError(f"mt2_reducescatter_bf16_accum(v2={use_v2}) failed rc={rc}")

    def allgather_fp32_to_bf16(
        self,
        local_fp32_shard: torch.Tensor,
        peer_dst_ptrs_c: Any,
        shard_elems: int,
        *,
        num_ctas: int = 112,
        use_v2: bool = True,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        assert self.ctx._mt2_ready, "MT2 Symmetric Window not initialized"
        assert local_fp32_shard.dtype == torch.float32 and local_fp32_shard.is_contiguous()
        st = self.ctx.pacer.active_stream(stream)
        if use_v2:
            assert self.ctx.has_intra_dev, "intra_dev_comm required for Pull_V2"
            rc = int(
                self.ctx.lib.commx_launch_mt2_allgather_fp32_to_bf16_v2(
                    self.ctx.handle,
                    local_fp32_shard.data_ptr(),
                    peer_dst_ptrs_c,
                    int(shard_elems),
                    self.local_rank,
                    self.local_world,
                    int(num_ctas),
                    stream_ptr(self.device, st),
                )
            )
        else:
            ep_in, ep_out = self.ctx.next_mt2_epochs()
            rc = int(
                self.ctx.lib.commx_launch_mt2_allgather_fp32_to_bf16(
                    local_fp32_shard.data_ptr(),
                    peer_dst_ptrs_c,
                    self.ctx._mt2_flag_ptrs_c,
                    int(shard_elems),
                    self.local_rank,
                    self.local_world,
                    ep_in,
                    ep_out,
                    int(num_ctas),
                    stream_ptr(self.device, st),
                )
            )
        if rc != 0:
            raise RuntimeError(f"mt2_allgather_fp32_to_bf16(v2={use_v2}) failed rc={rc}")

    def allreduce_residual_rmsnorm(
        self,
        peer_partial_ptrs_c: Any,
        residual_in: torch.Tensor,
        gamma: torch.Tensor,
        peer_res_out_ptrs_c: Any,
        peer_norm_out_ptrs_c: Any,
        *,
        M: int | None = None,
        eps: float = 1e-6,
        sp_sharded_out: bool = False,
        num_ctas: int | None = None,
        use_v2: bool = True,
        stream: torch.musa.Stream | None = None,
    ) -> None:
        assert self.ctx._mt2_ready, "MT2 Symmetric Window not initialized"
        assert residual_in.dtype == torch.bfloat16 and gamma.dtype == torch.bfloat16
        D = gamma.numel()
        if M is None:
            M = (residual_in.numel() // D) * (self.local_world if sp_sharded_out else 1)
        if num_ctas is None:
            num_ctas = (128 if sp_sharded_out else 112) if use_v2 else 56
        st = self.ctx.pacer.active_stream(stream)
        if use_v2:
            assert self.ctx.has_intra_dev, "intra_dev_comm required for Pull_V2"
            rc = int(
                self.ctx.lib.commx_launch_mt2_allreduce_residual_rmsnorm_v2(
                    self.ctx.handle,
                    peer_partial_ptrs_c,
                    residual_in.data_ptr(),
                    gamma.data_ptr(),
                    peer_res_out_ptrs_c,
                    peer_norm_out_ptrs_c,
                    int(M),
                    int(D),
                    float(eps),
                    self.local_rank,
                    self.local_world,
                    1 if sp_sharded_out else 0,
                    int(num_ctas),
                    stream_ptr(self.device, st),
                )
            )
        else:
            ep_in, ep_out = self.ctx.next_mt2_epochs()
            rc = int(
                self.ctx.lib.commx_launch_mt2_allreduce_residual_rmsnorm(
                    peer_partial_ptrs_c,
                    self.ctx._mt2_flag_ptrs_c,
                    residual_in.data_ptr(),
                    gamma.data_ptr(),
                    peer_res_out_ptrs_c,
                    peer_norm_out_ptrs_c,
                    int(M),
                    int(D),
                    float(eps),
                    self.local_rank,
                    self.local_world,
                    1 if sp_sharded_out else 0,
                    ep_in,
                    ep_out,
                    int(num_ctas),
                    stream_ptr(self.device, st),
                )
            )
        if rc != 0:
            raise RuntimeError(f"mt2_allreduce_residual_rmsnorm(v2={use_v2}) failed rc={rc}")
