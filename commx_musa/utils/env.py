"""Environment variable parsing, fail-closed MCCL guards, and runtime libmccl.so consistency checks."""
from __future__ import annotations

import os
import pathlib
import subprocess
from typing import Any


def get_env(name: str, default: str) -> str:
    """Resolve COMMX_MUSA_<name> environment variable with a default fallback."""
    v = os.environ.get(f"COMMX_MUSA_{name}")
    return v if v is not None else default


def configure_gdaki_env() -> None:
    """Apply safe MCCL 2.30.4pre GDAKI RoCEv2 defaults before communicator creation.

    1. Avoids mlx5 init2rtr syndrome 0xa3af1 (non-zero IB SL on RoCEv2) and null dmabuf fn pointers
       on MCCL 2.30.4pre + MUSA 5.2.0 (defaults MCCL_DMABUF_ENABLE=0 via setdefault, so MUSA 5.3.0+
       stacks with validated dmabuf support can explicitly opt in with MCCL_DMABUF_ENABLE=1).
    2. Fails closed with an actionable message if unversioned ``libmlx5.so`` is missing from the
       container: MCCL 2.30.4pre's ``doca_verbs_wrapper_init_once`` calls ``dlopen("libmlx5.so")``
       (without ``.1``) and jumps to NULL ``mlx5dv_devx_alloc_uar`` if the dev symlink is absent.
    """
    import ctypes

    try:
        ctypes.CDLL("libmlx5.so")
    except OSError as exc:
        raise RuntimeError(
            "[commx_musa] GDAKI GIN requires unversioned 'libmlx5.so' (MCCL 2.30.4pre's "
            "doca_verbs wrapper calls dlopen(\"libmlx5.so\") without the .1 suffix and crashes "
            "with SIGSEGV at NULL mlx5dv_devx_alloc_uar when absent). "
            "Fix inside container: ln -sf /usr/lib/x86_64-linux-gnu/libmlx5.so.1 "
            "/usr/lib/x86_64-linux-gnu/libmlx5.so"
        ) from exc

    os.environ.setdefault("MCCL_GIN_TYPE", "3")
    os.environ.setdefault("MCCL_IB_SL", "0")
    os.environ.setdefault("MCCL_DMABUF_ENABLE", "0")
    os.environ.setdefault("MCCL_IB_DATA_DIRECT", "0")
    os.environ.setdefault("DOCA_GPUNETIO_DISABLE_GDRCOPY", "1")


def check_mccl_p2p_env_guard(num_nodes: int, op_name: str) -> None:
    """Fail closed against the verified MCCL 2.30.4 proxy SIGSEGV combination on multi-node P2P/A2A."""
    if (
        num_nodes > 1
        and os.environ.get("MCCL_LOCAL_REGISTER") == "1"
        and os.environ.get("MCCL_NET_GDR_READ") == "1"
    ):
        raise RuntimeError(
            f"[commx_musa] Unsafe MCCL 2.30.4 environment for cross-node {op_name}: "
            "MCCL_LOCAL_REGISTER=1 + MCCL_NET_GDR_READ=1 triggers MCCL proxy SIGSEGV. "
            "Set MCCL_LOCAL_REGISTER=0 (recommended) or MCCL_NET_GDR_READ=0."
        )


def check_mccl_so(commx_so_path: str | pathlib.Path | None = None, *, strict: bool = False) -> dict[str, Any]:
    """Audit loaded libmccl.so consistency (inspired by DeepEP's check_nccl_so).

    Detects dual-loaded libmccl.so copies in /proc/self/maps (e.g., bundled torch_musa libmccl
    colliding with /usr/local/musa/lib/libmccl.so) and inspects ldd linkage of libmusa_commx.so.
    """
    mapped_mccl: list[str] = []
    maps_path = pathlib.Path("/proc/self/maps")
    if maps_path.exists():
        seen: set[str] = set()
        for line in maps_path.read_text(errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 6 and "libmccl.so" in parts[-1]:
                p = os.path.realpath(parts[-1])
                if p not in seen:
                    seen.add(p)
                    mapped_mccl.append(p)

    linked_mccl: list[str] = []
    if commx_so_path is not None and pathlib.Path(commx_so_path).exists():
        try:
            out = subprocess.check_output(["ldd", str(commx_so_path)], text=True, stderr=subprocess.DEVNULL)
            for line in out.splitlines():
                if "libmccl.so" in line and "=>" in line:
                    rhs = line.split("=>", 1)[1].strip().split()[0]
                    if rhs != "not":
                        linked_mccl.append(os.path.realpath(rhs))
        except Exception:
            pass

    consistent = (len(mapped_mccl) <= 1) and (
        not mapped_mccl or not linked_mccl or mapped_mccl[0] in linked_mccl
    )
    info = {
        "mapped_mccl": mapped_mccl,
        "linked_mccl": linked_mccl,
        "consistent": consistent,
    }
    if strict and not consistent:
        raise RuntimeError(f"[commx_musa] libmccl.so ABI mismatch detected: {info}")
    return info
