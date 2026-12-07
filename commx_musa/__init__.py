"""MUSA-CommX v2.1: Multi-Engine Communication Library for Moore Threads MTT S5000 (MP31)."""
from __future__ import annotations

from .buffers import (
    BufferBase,
    BucketBuffer,
    EPBuffer,
    SymMemPool,
    TPBuffer,
    plan_hbm_budget,
)
from .comm import (
    DOMAIN_ACE_INTRA,
    DOMAIN_INTRA,
    DOMAIN_RAIL,
    DOMAIN_WORLD,
    CommWatchdog,
    CommXContext,
    PacedStreamScheduler,
    find_commx_so,
)
from .compat import MusaCommX
from .utils import (
    check_mccl_p2p_env_guard,
    check_mccl_so as _check_mccl_so_raw,
    detect_compute_hcas,
    read_compute_rail_ack_to,
    read_gpu_hw_status,
)

__version__ = "2.1.0"


def check_mccl_so(*, strict: bool = False):
    """Audit libmccl.so runtime/linkage consistency against commx_musa's libmusa_commx.so."""
    try:
        so = find_commx_so()
    except RuntimeError:
        so = None
    return _check_mccl_so_raw(so, strict=strict)


__all__ = [
    "__version__",
    # Domain constants
    "DOMAIN_WORLD",
    "DOMAIN_INTRA",
    "DOMAIN_RAIL",
    "DOMAIN_ACE_INTRA",
    # DeepEP-style modular buffers & shared runtime context
    "CommXContext",
    "BufferBase",
    "SymMemPool",
    "TPBuffer",
    "BucketBuffer",
    "EPBuffer",
    "PacedStreamScheduler",
    "CommWatchdog",
    # Unified single-object facade over Buffer APIs
    "MusaCommX",
    # Utilities & planners
    "plan_hbm_budget",
    "check_mccl_so",
    "check_mccl_p2p_env_guard",
    "detect_compute_hcas",
    "read_compute_rail_ack_to",
    "read_gpu_hw_status",
]
