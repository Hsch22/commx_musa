"""Shared ctypes loader and unified CommXContext communicator lifecycle manager."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from .allocator import SymMemPool
from ..utils.env import configure_gdaki_env, get_env
from .pacer import PacedStreamScheduler
from .watchdog import CommWatchdog

DOMAIN_WORLD = 0
DOMAIN_INTRA = 1
DOMAIN_RAIL = 2
DOMAIN_ACE_INTRA = 3

_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None


def find_commx_so() -> Path:
    """Locate libmusa_commx.so via COMMX_MUSA_LIB, installed package dir, or repo build/."""
    env_lib = os.environ.get("COMMX_MUSA_LIB")
    if env_lib:
        p = Path(env_lib)
        if p.exists():
            return p
        raise RuntimeError(f"COMMX_MUSA_LIB points to missing file: {p}")

    pkg_dir = Path(__file__).resolve().parent.parent
    candidates = [
        pkg_dir / "libmusa_commx.so",
        pkg_dir.parent / "build" / "libmusa_commx.so",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise RuntimeError(
        f"Missing libmusa_commx.so (searched: {', '.join(str(c) for c in candidates)}). "
        "Build it first with: bash build.sh"
    )


def stream_ptr(device: torch.device, stream: torch.musa.Stream | int | None = None) -> int:
    if isinstance(stream, int):
        return stream
    s = torch.musa.current_stream(device) if stream is None else stream
    return int(s.musa_stream)


def get_lib() -> ctypes.CDLL:
    """Load libmusa_commx.so and bind full C ABI prototypes once per process."""
    global _LIB, _LIB_PATH
    if _LIB is not None:
        return _LIB

    so_path = find_commx_so()
    lib = ctypes.CDLL(str(so_path))
    vp = ctypes.c_void_p
    c_i = ctypes.c_int
    c_u32 = ctypes.c_uint32
    c_i64 = ctypes.c_int64
    c_sz = ctypes.c_size_t
    c_f32 = ctypes.c_float

    lib.commx_unique_id_size.argtypes = []
    lib.commx_unique_id_size.restype = c_i
    lib.commx_get_unique_id.argtypes = [vp]
    lib.commx_get_unique_id.restype = c_i
    lib.commx_init.argtypes = [vp, c_i, c_i, c_i, c_i, c_i]
    lib.commx_init.restype = vp
    lib.commx_init_intra_dev_comm.argtypes = [vp, c_i, c_i, c_i]
    lib.commx_init_intra_dev_comm.restype = c_i
    lib.commx_init_ace_intra.argtypes = [vp, vp]
    lib.commx_init_ace_intra.restype = c_i
    lib.commx_ace_ce_enabled.argtypes = [vp, ctypes.POINTER(c_i)]
    lib.commx_ace_ce_enabled.restype = c_i
    lib.commx_init_gin_dev_comm.argtypes = [vp, c_i, c_i, c_i, c_i, c_i, ctypes.POINTER(c_i)]
    lib.commx_init_gin_dev_comm.restype = c_i
    lib.commx_destroy.argtypes = [vp]
    lib.commx_destroy.restype = c_i
    lib.commx_abort.argtypes = [vp]
    lib.commx_abort.restype = c_i
    lib.commx_get_async_error.argtypes = [vp, ctypes.POINTER(c_i)]
    lib.commx_get_async_error.restype = c_i

    # Layer 4 C++ watchdog
    lib.commx_watchdog_start.argtypes = [vp, ctypes.c_double, ctypes.c_char_p, c_i]
    lib.commx_watchdog_start.restype = c_i
    lib.commx_watchdog_arm.argtypes = [vp, c_i]
    lib.commx_watchdog_arm.restype = None
    lib.commx_watchdog_touch.argtypes = [vp, c_i, c_i, c_i, ctypes.c_char_p]
    lib.commx_watchdog_touch.restype = None
    lib.commx_watchdog_stop.argtypes = [vp]
    lib.commx_watchdog_stop.restype = None

    # Layer 1 memory / windows / P2P / pointer guards
    lib.commx_validate_device_ptr.argtypes = [vp, c_sz, c_i, c_i]
    lib.commx_validate_device_ptr.restype = c_i
    lib.commx_query_device_caps.argtypes = [
        c_i, ctypes.POINTER(c_i), ctypes.POINTER(c_i), ctypes.POINTER(c_i),
    ]
    lib.commx_query_device_caps.restype = c_i
    lib.commx_register_buffer.argtypes = [vp, c_i, vp, c_sz, ctypes.POINTER(vp)]
    lib.commx_register_buffer.restype = c_i
    lib.commx_deregister_buffer.argtypes = [vp, c_i, vp]
    lib.commx_deregister_buffer.restype = c_i
    lib.commx_probe_symmetric_window.argtypes = [
        vp, c_i, vp, c_sz,
        ctypes.POINTER(c_i), ctypes.POINTER(c_i), ctypes.POINTER(c_i), ctypes.POINTER(c_i),
    ]
    lib.commx_probe_symmetric_window.restype = c_i
    lib.commx_last_mccl_alloc.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(c_sz)]
    lib.commx_last_mccl_alloc.restype = None
    lib.commx_sym_window_register_only.argtypes = [vp, c_i, vp, c_sz, ctypes.POINTER(vp)]
    lib.commx_sym_window_register_only.restype = c_i
    lib.commx_sym_window_register_lsa.argtypes = [
        vp, c_i, vp, c_sz, ctypes.POINTER(vp), ctypes.POINTER(ctypes.c_uint64), c_i,
    ]
    lib.commx_sym_window_register_lsa.restype = c_i
    lib.commx_sym_window_deregister.argtypes = [vp, c_i, vp]
    lib.commx_sym_window_deregister.restype = c_i
    lib.commx_enable_all_p2p.argtypes = [c_i, c_i]
    lib.commx_enable_all_p2p.restype = c_i

    # Engine A v2 (Pull_V2)
    lib.commx_launch_mt2_reducescatter_bf16_accum_v2.argtypes = [
        vp, vp, vp, c_i64, c_i, c_i, c_i, c_i, vp,
    ]
    lib.commx_launch_mt2_reducescatter_bf16_accum_v2.restype = c_i
    lib.commx_launch_mt2_allgather_fp32_to_bf16_v2.argtypes = [
        vp, vp, vp, c_i64, c_i, c_i, c_i, vp,
    ]
    lib.commx_launch_mt2_allgather_fp32_to_bf16_v2.restype = c_i
    lib.commx_launch_mt2_allreduce_residual_rmsnorm_v2.argtypes = [
        vp, vp, vp, vp, vp, vp, c_i64, c_i64, c_f32, c_i, c_i, c_i, c_i, vp,
    ]
    lib.commx_launch_mt2_allreduce_residual_rmsnorm_v2.restype = c_i

    # Engine A legacy v1
    lib.commx_launch_mt2_reducescatter_bf16_accum.argtypes = [
        vp, vp, vp, c_i64, c_i, c_i, c_i, c_u32, c_u32, c_i, vp,
    ]
    lib.commx_launch_mt2_reducescatter_bf16_accum.restype = c_i
    lib.commx_launch_mt2_allgather_fp32_to_bf16.argtypes = [
        vp, vp, vp, c_i64, c_i, c_i, c_u32, c_u32, c_i, vp,
    ]
    lib.commx_launch_mt2_allgather_fp32_to_bf16.restype = c_i
    lib.commx_launch_mt2_allreduce_residual_rmsnorm.argtypes = [
        vp, vp, vp, vp, vp, vp, c_i64, c_i64, c_f32, c_i, c_i, c_i, c_u32, c_u32, c_i, vp,
    ]
    lib.commx_launch_mt2_allreduce_residual_rmsnorm.restype = c_i

    # Engine C Device-Side (LLA2A + GIN GDAKI)
    lib.commx_launch_lla2a_alltoall_u64.argtypes = [vp, vp, vp, c_i, c_i, c_i, vp]
    lib.commx_launch_lla2a_alltoall_u64.restype = c_i
    lib.commx_launch_gin_barrier.argtypes = [vp, c_i, c_i, c_i, vp]
    lib.commx_launch_gin_barrier.restype = c_i
    lib.commx_launch_gin_ring_put.argtypes = [vp, c_i, vp, vp, c_sz, c_i, c_i, c_i, vp]
    lib.commx_launch_gin_ring_put.restype = c_i
    lib.commx_launch_gin_alltoall.argtypes = [vp, c_i, vp, vp, c_sz, c_i, c_i, vp]
    lib.commx_launch_gin_alltoall.restype = c_i

    # Engine B / A-CE collectives
    lib.commx_allgather_bf16.argtypes = [vp, c_i, vp, vp, c_sz, vp]
    lib.commx_allgather_bf16.restype = c_i
    lib.commx_reducescatter_sum_bf16.argtypes = [vp, c_i, vp, vp, c_sz, vp]
    lib.commx_reducescatter_sum_bf16.restype = c_i
    lib.commx_broadcast_bf16.argtypes = [vp, c_i, vp, c_sz, c_i, vp]
    lib.commx_broadcast_bf16.restype = c_i
    lib.commx_allreduce_bf16.argtypes = [vp, c_i, vp, vp, c_sz, c_i, vp]
    lib.commx_allreduce_bf16.restype = c_i
    lib.commx_allreduce_f32.argtypes = [vp, c_i, vp, vp, c_sz, c_i, vp]
    lib.commx_allreduce_f32.restype = c_i
    lib.commx_allreduce_f64.argtypes = [vp, c_i, vp, vp, c_sz, c_i, vp]
    lib.commx_allreduce_f64.restype = c_i

    # Engine C host collectives
    lib.commx_alltoall_bf16.argtypes = [vp, c_i, vp, vp, c_sz, vp]
    lib.commx_alltoall_bf16.restype = c_i
    lib.commx_alltoallv_bf16.argtypes = [vp, c_i, vp, vp, vp, vp, vp, vp, c_i, vp]
    lib.commx_alltoallv_bf16.restype = c_i
    lib.commx_ring_p2p_bf16.argtypes = [vp, c_i, vp, c_sz, c_i, vp, c_sz, c_i, vp]
    lib.commx_ring_p2p_bf16.restype = c_i

    # Vectorized local helpers
    lib.commx_launch_fp32_to_bf16_vec.argtypes = [vp, vp, c_i64, vp]
    lib.commx_launch_bf16_add_inplace_vec.argtypes = [vp, vp, c_i64, vp]
    lib.commx_launch_f32_scale_copy_vec.argtypes = [vp, vp, c_i64, c_f32, vp]

    _LIB = lib
    _LIB_PATH = so_path
    return _LIB


class CommXContext:
    """Shared MUSA-CommX runtime context owning MCCL communicators, SymMemPool, Pacer, and Watchdog.

    A single ``CommXContext`` can be shared across ``TPBuffer``, ``BucketBuffer``, and ``EPBuffer``
    so 3D/4D parallel workloads avoid duplicating MCCL communicators or HBM pools.
    """

    def __init__(
        self,
        rank: int,
        world: int,
        local_rank: int,
        device: torch.device,
        *,
        local_world: int | None = None,
        group: dist.ProcessGroup | None = None,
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
        self.rank = int(rank)
        self.world = int(world)
        self.local_rank = int(local_rank)
        self.local_world = (
            int(local_world)
            if local_world is not None
            else int(os.environ.get("LOCAL_WORLD_SIZE", str(min(world, 8))))
        )
        self.node_rank = self.rank // max(1, self.local_world)
        self.num_nodes = max(1, self.world // max(1, self.local_world))
        self.device = device
        self.group = group
        self.lib = get_lib()
        self.so_path = find_commx_so()

        self.handle: ctypes.c_void_p | None = None
        self.has_hier = False
        self.has_intra_dev = False
        self.has_intra_lla2a = False
        self.has_ace_ce = False
        self.ace_ce_enabled = 0
        self.ce_stream: torch.musa.Stream | None = None
        self.has_world_gin = False
        self.has_rail_gin = False
        self.gin_props: dict[str, int] = {}

        self._mt2_ready = False
        self._mt2_epoch = 0
        self._mt2_flag_buf: torch.Tensor | None = None
        self._mt2_flag_ptrs_c: Any = None
        self._closed = False

        want_ace_ce = (get_env("ACE_CE", "0") == "1") if enable_ace_ce is None else bool(enable_ace_ce)
        want_world_gin = (get_env("GIN", "0") == "1") if enable_world_gin is None else bool(enable_world_gin)
        if want_world_gin or enable_rail_gin:
            configure_gdaki_env()

        if self.world > 1:
            uid_sz = int(self.lib.commx_unique_id_size())
            uid_cpu = torch.zeros(uid_sz, dtype=torch.uint8, device="cpu")
            if self.rank == 0:
                rc = int(self.lib.commx_get_unique_id(uid_cpu.data_ptr()))
                if rc != 0:
                    raise RuntimeError(f"commx_get_unique_id failed rc={rc}")
            uid_dev = uid_cpu.to(device)
            dist.broadcast(uid_dev, src=0, group=self.group)
            torch.musa.synchronize(device)
            uid_bcast = uid_dev.cpu().contiguous()
            del uid_dev, uid_cpu

            h = self.lib.commx_init(
                uid_bcast.data_ptr(),
                self.rank,
                self.world,
                self.local_rank,
                self.local_world,
                1 if (build_hier and self.num_nodes > 1) else 0,
            )
            if not h:
                raise RuntimeError(
                    f"commx_init failed on rank={self.rank}/{self.world} local_rank={self.local_rank}"
                )
            self.handle = ctypes.c_void_p(h)
            self.has_hier = bool(build_hier and self.num_nodes > 1)

        # Layer 1: Symmetric Zero-Copy Memory Pool
        self.pool = SymMemPool(
            self.lib,
            self.so_path,
            self.handle,
            self.rank,
            self.world,
            self.local_rank,
            self.local_world,
            device,
        )

        if enable_mt2_ipc:
            self.ensure_mt2_ipc(
                mt2_arena_mb=mt2_arena_mb,
                enable_intra_lla2a=enable_intra_lla2a,
                lla2a_blocks=lla2a_blocks,
                lla2a_slots=lla2a_slots,
            )

        if want_ace_ce:
            self.ensure_ace_ce()

        if want_world_gin or enable_rail_gin:
            self.ensure_gin(
                enable_world_gin=want_world_gin,
                enable_rail_gin=enable_rail_gin,
                gin_contexts=gin_contexts,
            )

        # Layer 3: Paced Stream Scheduler
        self.pacer = PacedStreamScheduler(
            device,
            credit_window=credit_window,
            strict_sync=strict_sync,
            use_dedicated_comm_stream=False,
        )

        # Layer 4: Dual-Layer Watchdog
        self.watchdog = CommWatchdog(
            self.lib,
            self.handle,
            self.rank,
            self.world,
            self.local_rank,
            device,
            timeout_sec=watchdog_timeout_sec,
            poll_sec=watchdog_poll_sec,
            dump_dir=watchdog_dump_dir,
        )
        if enable_watchdog and self.world > 1:
            self.watchdog.start(armed=watchdog_start_armed)

    @classmethod
    def from_process_group(
        cls,
        group: dist.ProcessGroup | None = None,
        *,
        local_rank: int | None = None,
        local_world: int | None = None,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> CommXContext:
        """Create a CommXContext directly from an initialized torch.distributed process group."""
        if not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before CommXContext.from_process_group()")
        rank = dist.get_rank(group=group)
        world = dist.get_world_size(group=group)
        lr = int(os.environ.get("LOCAL_RANK", str(rank % max(1, torch.musa.device_count())))) if local_rank is None else int(local_rank)
        lw = int(os.environ.get("LOCAL_WORLD_SIZE", str(min(world, torch.musa.device_count() or 8)))) if local_world is None else int(local_world)
        dev = torch.device(f"musa:{lr}") if device is None else device
        return cls(rank, world, lr, dev, local_world=lw, group=group, **kwargs)

    @property
    def intra_domain(self) -> int:
        return DOMAIN_INTRA if self.has_hier else DOMAIN_WORLD

    def ensure_mt2_ipc(
        self,
        *,
        mt2_arena_mb: int = 8,
        enable_intra_lla2a: bool = False,
        lla2a_blocks: int = 14,
        lla2a_slots: int = 512,
    ) -> None:
        if self.local_world <= 1 or self.handle is None:
            return
        if self.local_world > 8:
            raise RuntimeError(f"MT2 Full-Mesh supports local_world <= 8, got {self.local_world}")
        if self._mt2_ready:
            if enable_intra_lla2a and not self.has_intra_lla2a:
                raise RuntimeError(
                    "CommXContext already initialized intra_dev_comm without LLA2A; "
                    "pass enable_intra_lla2a=True when constructing CommXContext."
                )
            return

        self.lib.commx_enable_all_p2p(self.local_rank, self.local_world)
        arena_bytes = max(2, int(mt2_arena_mb)) * 1024 * 1024
        self.pool.init_sym_arena(arena_bytes, domain=self.intra_domain)
        self._mt2_flag_buf, self._mt2_flag_ptrs_c = self.pool.alloc_sym_tensor(
            (64, 8), torch.int32, zero=True
        )
        self.pool.set_sym_arena_mark()

        rc_dev = int(
            self.lib.commx_init_intra_dev_comm(
                self.handle,
                130,
                int(lla2a_blocks) if enable_intra_lla2a else 0,
                int(lla2a_slots) if enable_intra_lla2a else 0,
            )
        )
        if rc_dev != 0:
            raise RuntimeError(f"commx_init_intra_dev_comm failed rc={rc_dev} on rank={self.rank}")
        self.has_intra_dev = True
        self.has_intra_lla2a = bool(enable_intra_lla2a)
        torch.musa.synchronize(self.device)
        self._mt2_ready = True

    def ensure_ace_ce(self) -> None:
        if self.has_ace_ce or self.local_world <= 1 or self.handle is None:
            return
        uid_sz = int(self.lib.commx_unique_id_size())
        my_uid: bytes | None = None
        if self.local_rank == 0:
            ubuf = (ctypes.c_ubyte * uid_sz)()
            rc = int(self.lib.commx_get_unique_id(ubuf))
            if rc != 0:
                raise RuntimeError(f"commx_get_unique_id(ace) failed rc={rc}")
            my_uid = bytes(ubuf)
        all_uids: list[bytes | None] = [None] * self.world
        dist.all_gather_object(all_uids, my_uid, group=self.group)
        node_uid = all_uids[self.node_rank * self.local_world]
        assert node_uid is not None
        uid_arr = (ctypes.c_ubyte * uid_sz).from_buffer_copy(node_uid)
        rc_ace = int(self.lib.commx_init_ace_intra(self.handle, uid_arr))
        if rc_ace != 0:
            raise RuntimeError(f"commx_init_ace_intra failed rc={rc_ace} on rank={self.rank}")
        ce_en = ctypes.c_int(0)
        self.lib.commx_ace_ce_enabled(self.handle, ctypes.byref(ce_en))
        self.ace_ce_enabled = int(ce_en.value)
        self.has_ace_ce = True
        self.ce_stream = torch.musa.Stream(self.device, priority=-2)

    def ensure_gin(
        self,
        *,
        enable_world_gin: bool = True,
        enable_rail_gin: bool = False,
        gin_contexts: int = 4,
    ) -> None:
        if self.world <= 1 or self.handle is None:
            return
        if enable_world_gin and self.has_world_gin:
            return
        if not enable_world_gin and enable_rail_gin and self.has_rail_gin:
            return

        configure_gdaki_env()
        p6 = (ctypes.c_int * 6)()
        if enable_world_gin:
            rc_wg = int(self.lib.commx_init_gin_dev_comm(self.handle, 0, int(gin_contexts), 16, 16, 4, p6))
            self.gin_props = {
                "deviceApiSupport": int(p6[0]),
                "multimemSupport": int(p6[1]),
                "ginType": int(p6[2]),
                "railedGinType": int(p6[3]),
                "nLsaTeams": int(p6[4]),
                "hostRmaSupport": int(p6[5]),
            }
            if rc_wg != 0:
                raise RuntimeError(f"commx_init_gin_dev_comm(world/FULL) failed rc={rc_wg}, props={self.gin_props}")
            self.has_world_gin = True
            self.has_rail_gin = True
        elif enable_rail_gin:
            rc_rg = int(self.lib.commx_init_gin_dev_comm(self.handle, 1, int(gin_contexts), 16, 16, 4, p6))
            self.gin_props = {
                "deviceApiSupport": int(p6[0]),
                "multimemSupport": int(p6[1]),
                "ginType": int(p6[2]),
                "railedGinType": int(p6[3]),
                "nLsaTeams": int(p6[4]),
                "hostRmaSupport": int(p6[5]),
            }
            if rc_rg != 0:
                raise RuntimeError(f"commx_init_gin_dev_comm(rail) failed rc={rc_rg}, props={self.gin_props}")
            self.has_rail_gin = True

    def next_mt2_epochs(self) -> tuple[int, int]:
        self._mt2_epoch += 2
        return (self._mt2_epoch - 1, self._mt2_epoch)

    def probe_symmetric_window(self, tensor: torch.Tensor, domain: int = DOMAIN_WORLD) -> dict[str, int]:
        win_rc, lsa_rc, gin_type, dev_ok = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        self.lib.commx_probe_symmetric_window(
            self.handle,
            domain,
            tensor.data_ptr(),
            tensor.numel() * tensor.element_size(),
            ctypes.byref(win_rc),
            ctypes.byref(lsa_rc),
            ctypes.byref(gin_type),
            ctypes.byref(dev_ok),
        )
        return {
            "win_rc": win_rc.value,
            "lsa_rc": lsa_rc.value,
            "gin_type": gin_type.value,
            "device_api_support": dev_ok.value,
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "has_hier": self.has_hier,
            "has_intra_dev": self.has_intra_dev,
            "has_intra_lla2a": self.has_intra_lla2a,
            "has_ace_ce": self.has_ace_ce,
            "ace_ce_enabled": self.ace_ce_enabled,
            "has_world_gin": self.has_world_gin,
            "has_rail_gin": self.has_rail_gin,
            "gin_props": dict(self.gin_props),
        }

    def drain(self) -> None:
        self.pacer.drain(watchdog=self.watchdog)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.watchdog.stop()
        try:
            self.pacer.drain()
        except Exception:
            pass
        self.pool.close()
        if self.handle is not None:
            try:
                self.lib.commx_destroy(self.handle)
            finally:
                self.handle = None

    def __enter__(self) -> CommXContext:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
