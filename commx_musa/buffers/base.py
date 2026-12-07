"""DeepEP-style BufferBase managing ownership or sharing of a CommXContext."""
from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from ..comm.handle import DOMAIN_WORLD, CommXContext


class BufferBase:
    """Base communication buffer class (DeepEP-style abstraction for MUSA-CommX).

    Each domain buffer (``TPBuffer``, ``BucketBuffer``, ``EPBuffer``) can either:
      1. Attach to an existing shared ``CommXContext`` (recommended for hybrid 3D/4D training so
         MCCL communicators and symmetric memory pools are allocated once), OR
      2. Construct and own its own ``CommXContext`` directly from ``torch.distributed``.
    """

    def __init__(
        self,
        ctx: CommXContext | None = None,
        *,
        group: dist.ProcessGroup | None = None,
        **ctx_kwargs: Any,
    ) -> None:
        if ctx is not None:
            self.ctx = ctx
            self._owns_ctx = False
        else:
            self.ctx = CommXContext.from_process_group(group=group, **ctx_kwargs)
            self._owns_ctx = True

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
    def pool(self):
        return self.ctx.pool

    @property
    def pacer(self):
        return self.ctx.pacer

    @property
    def watchdog(self):
        return self.ctx.watchdog

    def alloc_registered_tensor(
        self,
        shape: tuple[int, ...] | int,
        dtype: torch.dtype,
        *,
        zero: bool = False,
        domain: int = DOMAIN_WORLD,
    ) -> torch.Tensor:
        return self.ctx.pool.alloc_registered_tensor(shape, dtype, zero=zero, domain=domain)

    def register_tensor(self, tensor: torch.Tensor, *, domain: int = DOMAIN_WORLD) -> None:
        self.ctx.pool.register_tensor(tensor, domain=domain)

    def probe_symmetric_window(self, tensor: torch.Tensor, domain: int = DOMAIN_WORLD) -> dict[str, int]:
        return self.ctx.probe_symmetric_window(tensor, domain=domain)

    def drain(self) -> None:
        self.ctx.drain()

    def close(self) -> None:
        if self._owns_ctx:
            self.ctx.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
