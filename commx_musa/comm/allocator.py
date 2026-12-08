"""Layer 1: Symmetric Zero-Copy Memory Pool & HBM Watermark Planner (isolated from expandable_segments)."""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import torch

_DOMAIN_WORLD = 0
_DOMAIN_INTRA = 1
_DOMAIN_ACE_INTRA = 3

_MCCL_PLUGGABLE_ALLOC = None
_RAW_PLUGGABLE_ALLOC = None


def plan_hbm_budget(world: int, *, total_vram_gib: float = 79.92) -> dict[str, Any]:
    """Layer 1 HBM Watermark Planner targeting physical LMA <= ~68 GiB on 80 GiB MTT S5000."""
    if world <= 16:
        return {
            "cpu_adam": True,
            "bucket_k": 2,
            "gpu_arena_gib": 6.0,
            "host_pin_slab_gib": 2.0,
            "credit_window": 1,
            "expected_lma_gib": 66.5,
            "total_vram_gib": total_vram_gib,
        }
    return {
        "cpu_adam": False,
        "bucket_k": 5,
        "gpu_arena_gib": 8.0,
        "host_pin_slab_gib": 2.0,
        "credit_window": 1,
        "expected_lma_gib": 67.5,
        "total_vram_gib": total_vram_gib,
    }


class SymMemPool:
    """Layer 1: Symmetric Zero-Copy Memory Manager isolated from PyTorch expandable_segments.

    Provides:
      - ``alloc_registered_tensor``: ``mcclMemAlloc``-backed tensor registered with ``mcclCommRegister``
      - ``alloc_window_tensor``: 2 MiB-aligned dedicated ``mcclMemAlloc`` buffer registered as an
        ``MCCL_WIN_COLL_SYMMETRIC`` window (for Zero-MP ACE/CE or Multi-Node GDAKI GIN RDMA)
      - ``init_sym_arena`` / ``alloc_sym_tensor``: single 2 MiB-aligned symmetric window arena with
        pre-resolved ``mcclGetLsaDevicePointer`` peer addresses and 256-byte bump allocation
      - ``alloc_raw_tensor``: raw ``musaMalloc`` tensor outside expandable_segments
    """

    def __init__(
        self,
        lib: ctypes.CDLL,
        so_path: Path,
        comm_handle: ctypes.c_void_p | None,
        rank: int,
        world: int,
        local_rank: int,
        local_world: int,
        device: torch.device,
    ) -> None:
        self.lib = lib
        self.so_path = so_path
        self.handle = comm_handle
        self.rank = rank
        self.world = world
        self.local_rank = local_rank
        self.local_world = local_world
        self.device = device
        self._reg_entries: list[tuple[torch.Tensor, int, ctypes.c_void_p]] = []
        self._win_entries: list[tuple[torch.Tensor, Any, int, ctypes.c_void_p]] = []
        self._sym_arenas: list[dict[str, Any]] = []
        self._raw_tensors: list[torch.Tensor] = []

        global _MCCL_PLUGGABLE_ALLOC, _RAW_PLUGGABLE_ALLOC
        if _MCCL_PLUGGABLE_ALLOC is None:
            _MCCL_PLUGGABLE_ALLOC = torch.musa.MUSAPluggableAllocator(
                str(self.so_path), "commx_mccl_alloc", "commx_mccl_free"
            )
        if _RAW_PLUGGABLE_ALLOC is None:
            _RAW_PLUGGABLE_ALLOC = torch.musa.MUSAPluggableAllocator(
                str(self.so_path), "commx_raw_alloc", "commx_raw_free"
            )
        self._mccl_pool = torch.musa.MemPool(_MCCL_PLUGGABLE_ALLOC.allocator())
        self._raw_pool = torch.musa.MemPool(_RAW_PLUGGABLE_ALLOC.allocator())

    def alloc_raw_tensor(
        self,
        shape: tuple[int, ...] | int,
        dtype: torch.dtype,
        *,
        zero: bool = False,
    ) -> torch.Tensor:
        if isinstance(shape, int):
            shape = (shape,)
        with torch.musa.use_mem_pool(self._raw_pool):
            t = torch.zeros(shape, dtype=dtype, device=self.device) if zero else torch.empty(shape, dtype=dtype, device=self.device)
        return t

    def alloc_registered_tensor(
        self,
        shape: tuple[int, ...] | int,
        dtype: torch.dtype,
        *,
        zero: bool = False,
        domain: int = _DOMAIN_WORLD,
        register_domains: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        if isinstance(shape, int):
            shape = (shape,)
        with torch.musa.use_mem_pool(self._mccl_pool):
            t = torch.zeros(shape, dtype=dtype, device=self.device) if zero else torch.empty(shape, dtype=dtype, device=self.device)
        if self.handle is not None and self.world > 1:
            doms = (domain,) if register_domains is None else register_domains
            nbytes = t.numel() * t.element_size()
            for d in doms:
                reg = ctypes.c_void_p()
                rc = int(self.lib.commx_register_buffer(self.handle, d, t.data_ptr(), nbytes, ctypes.byref(reg)))
                if rc == 0 and reg.value:
                    self._reg_entries.append((t, d, reg))
        return t

    def alloc_window_tensor(
        self,
        shape: tuple[int, ...] | int,
        dtype: torch.dtype,
        *,
        zero: bool = False,
        domain: int = _DOMAIN_ACE_INTRA,
    ) -> tuple[torch.Tensor, ctypes.c_void_p]:
        """Allocate a dedicated 2 MiB-aligned mcclMemAlloc tensor and register an MCCL symmetric window."""
        if self.handle is None:
            raise RuntimeError("alloc_window_tensor requires initialized communicator")
        if isinstance(shape, int):
            shape = (shape,)
        numel = 1
        for d in shape:
            numel *= int(d)
        elem_sz = torch.empty((), dtype=dtype).element_size()
        nbytes = numel * elem_sz
        gran = 2 * 1024 * 1024
        aligned = ((nbytes + gran - 1) // gran) * gran

        private_pool = torch.musa.MemPool(_MCCL_PLUGGABLE_ALLOC.allocator())
        with torch.musa.use_mem_pool(private_pool):
            raw_u8 = (
                torch.zeros(aligned, dtype=torch.uint8, device=self.device)
                if zero
                else torch.empty(aligned, dtype=torch.uint8, device=self.device)
            )
        base_ptr = ctypes.c_uint64(0)
        alloc_sz = ctypes.c_size_t(0)
        self.lib.commx_last_mccl_alloc(ctypes.byref(base_ptr), ctypes.byref(alloc_sz))
        t_ptr = int(raw_u8.data_ptr())
        if t_ptr != int(base_ptr.value) or int(alloc_sz.value) < aligned:
            raise RuntimeError(
                f"Window base pointer mismatch: tensor={hex(t_ptr)} vs mcclMemAlloc={hex(base_ptr.value)}"
            )
        win = ctypes.c_void_p()
        rc = int(
            self.lib.commx_sym_window_register_only(
                self.handle, domain, ctypes.c_void_p(t_ptr), int(alloc_sz.value), ctypes.byref(win)
            )
        )
        if rc != 0 or not win.value:
            raise RuntimeError(
                f"commx_sym_window_register_only(domain={domain}) failed rc={rc} on rank {self.rank}"
            )
        view = raw_u8[:nbytes].view(dtype).view(shape)
        self._win_entries.append((raw_u8, private_pool, domain, win))
        return view, win

    def register_tensor(self, t: torch.Tensor, *, domain: int = _DOMAIN_WORLD) -> None:
        if self.handle is None or self.world <= 1:
            return
        nbytes = t.numel() * t.element_size()
        reg = ctypes.c_void_p()
        rc = int(self.lib.commx_register_buffer(self.handle, domain, t.data_ptr(), nbytes, ctypes.byref(reg)))
        if rc <= -3000:
            raise RuntimeError(
                f"commx_register_buffer rejected tensor (rc={rc}, ptr={hex(int(t.data_ptr()))}, "
                f"bytes={nbytes}, device={t.device}): must be valid MUSA device memory on rank's GPU."
            )
        if rc == 0 and reg.value:
            self._reg_entries.append((t, domain, reg))

    def init_sym_arena(self, arena_bytes: int, *, domain: int = _DOMAIN_INTRA) -> None:
        if self.handle is None or self.local_world <= 1:
            raise RuntimeError("SymArena requires initialized communicator with local_world > 1")
        gran = 2 * 1024 * 1024
        aligned_bytes = ((int(arena_bytes) + gran - 1) // gran) * gran
        private_pool = torch.musa.MemPool(_MCCL_PLUGGABLE_ALLOC.allocator())
        with torch.musa.use_mem_pool(private_pool):
            arena_u8 = torch.zeros(aligned_bytes, dtype=torch.uint8, device=self.device)
        base_ptr = ctypes.c_uint64(0)
        alloc_sz = ctypes.c_size_t(0)
        self.lib.commx_last_mccl_alloc(ctypes.byref(base_ptr), ctypes.byref(alloc_sz))
        t_ptr = int(arena_u8.data_ptr())
        if t_ptr != int(base_ptr.value) or int(alloc_sz.value) < aligned_bytes:
            raise RuntimeError(
                f"SymArena base pointer mismatch: tensor_ptr={hex(t_ptr)} vs mcclMemAlloc_base={hex(base_ptr.value)} "
                f"(alloc_sz={alloc_sz.value}, req={aligned_bytes})"
            )
        win = ctypes.c_void_p()
        peer_bases = (ctypes.c_uint64 * self.local_world)()
        rc = int(
            self.lib.commx_sym_window_register_lsa(
                self.handle,
                domain,
                ctypes.c_void_p(t_ptr),
                int(alloc_sz.value),
                ctypes.byref(win),
                peer_bases,
                self.local_world,
            )
        )
        if rc != 0 or not win.value:
            raise RuntimeError(f"commx_sym_window_register_lsa failed rc={rc} on rank {self.rank}")
        self._sym_arenas.append(
            {
                "pool": private_pool,
                "buf": arena_u8,
                "domain": domain,
                "win": win,
                "peer_bases": [int(peer_bases[p]) for p in range(self.local_world)],
                "capacity": aligned_bytes,
                "offset": 0,
                "mark": 0,
            }
        )

    def alloc_sym_tensor(
        self,
        shape: tuple[int, ...] | int,
        dtype: torch.dtype,
        *,
        zero: bool = False,
        arena_idx: int = -1,
    ) -> tuple[torch.Tensor, Any]:
        if not self._sym_arenas:
            raise RuntimeError("SymArena not initialized; call init_sym_arena() first")
        if isinstance(shape, int):
            shape = (shape,)
        numel = 1
        for d in shape:
            numel *= int(d)
        elem_sz = torch.empty((), dtype=dtype).element_size()
        nbytes = numel * elem_sz
        arena = self._sym_arenas[arena_idx]
        off = (arena["offset"] + 255) & ~255
        if off + nbytes > arena["capacity"]:
            raise RuntimeError(
                f"SymArena out of memory: need {nbytes} bytes at off={off}, capacity={arena['capacity']} bytes."
            )
        arena["offset"] = off + nbytes
        view = arena["buf"][off : off + nbytes].view(dtype).view(shape)
        if zero:
            view.zero_()
        peer_ptrs_c = (ctypes.c_uint64 * self.local_world)(*[b + off for b in arena["peer_bases"]])
        return view, peer_ptrs_c

    def set_sym_arena_mark(self, arena_idx: int = -1) -> None:
        if self._sym_arenas:
            self._sym_arenas[arena_idx]["mark"] = self._sym_arenas[arena_idx]["offset"]

    def reset_sym_arena(self, arena_idx: int = -1) -> None:
        if self._sym_arenas:
            self._sym_arenas[arena_idx]["offset"] = self._sym_arenas[arena_idx]["mark"]

    def close(self) -> None:
        try:
            torch.musa.synchronize(self.device)
        except Exception:
            pass
        if self.handle is not None:
            for _, _, d, win in reversed(self._win_entries):
                try:
                    self.lib.commx_sym_window_deregister(self.handle, d, win)
                except Exception:
                    pass
            for arena in reversed(self._sym_arenas):
                try:
                    self.lib.commx_sym_window_deregister(self.handle, arena["domain"], arena["win"])
                except Exception:
                    pass
            for _, d, reg in reversed(self._reg_entries):
                try:
                    self.lib.commx_deregister_buffer(self.handle, d, reg)
                except Exception:
                    pass
        self._win_entries.clear()
        self._sym_arenas.clear()
        self._reg_entries.clear()
        self._raw_tensors.clear()
