"""Safe hardware telemetry helpers for Moore Threads MTT S5000 (MP31) nodes.

Safety invariant: NEVER reads /sys/kernel/mm/memory_peers/mt_peermem/* (kernel NULL-deref hazard
when mt_peermem loads before mtgpu).
"""
from __future__ import annotations

import os
import pathlib
import re
import subprocess

# Default compute RoCE rail subnet matcher (override via COMMX_MUSA_ROCE_SUBNET_REGEX).
# Out-of-band storage NICs reside on separate subnets and are excluded automatically.
_COMPUTE_ROCE_RE = re.compile(
    os.environ.get("COMMX_MUSA_ROCE_SUBNET_REGEX", r"\b172\.[1-9]1\.(\d+)\.\d+/")
)
_IBDEV_UP_RE = re.compile(r"^(mlx5_\d+)\s+port\s+(\d+)\s+==>\s+(\S+)\s+\(Up\)")


def detect_compute_hcas() -> list[str]:
    """Dynamically discover active 8x400G compute RoCE HCAs sorted by rail index on this host.

    Inside minimal containers where ``ibdev2netdev`` is not installed, parses ``MCCL_IB_HCA``
    (set per-node by ``scripts/run_multinode.sh`` via ``scripts/detect_roce_hcas.sh``) so
    ``/sys/class/infiniband/*/hw_counters/local_ack_timeout_err`` telemetry remains active.
    """
    try:
        ip_out = subprocess.check_output(["ip", "-4", "-br", "addr"], text=True, stderr=subprocess.DEVNULL)
        roce_rail: dict[str, int] = {}
        for line in ip_out.splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            m = _COMPUTE_ROCE_RE.search(parts[2])
            if m:
                roce_rail[parts[0]] = int(m.group(1))
        ib_out = subprocess.check_output(["ibdev2netdev"], text=True, stderr=subprocess.DEVNULL)
        hcas: list[tuple[int, str]] = []
        for line in ib_out.splitlines():
            m = _IBDEV_UP_RE.match(line)
            if m and m.group(3) in roce_rail:
                hcas.append((roce_rail[m.group(3)], f"{m.group(1)}:{m.group(2)}"))
        hcas.sort(key=lambda x: x[0])
        if hcas:
            return [h for _, h in hcas]
    except Exception:
        pass

    env_hca = os.environ.get("MCCL_IB_HCA", "").strip()
    if env_hca and not env_hca.startswith("^"):
        cleaned = env_hca.lstrip("=")
        parsed = []
        for tok in cleaned.split(","):
            tok = tok.strip()
            if not tok:
                continue
            parsed.append(tok if ":" in tok else f"{tok}:1")
        return parsed
    return []


def read_compute_rail_ack_to() -> dict[str, int]:
    """Read local_ack_timeout_err exclusively on active compute RoCE rails (172.[1-9]1.*)."""
    res: dict[str, int] = {}
    for dev_port in detect_compute_hcas():
        dev, port = dev_port.split(":", 1)
        p = pathlib.Path(f"/sys/class/infiniband/{dev}/ports/{port}/hw_counters/local_ack_timeout_err")
        if p.exists():
            try:
                res[dev_port] = int(p.read_text().strip())
            except Exception:
                pass
    return res


def read_gpu_hw_status(local_rank: int) -> str:
    """Read driver/firmware/HWR status for a local MTT S5000 GPU from /proc/driver/musa."""
    p = pathlib.Path(f"/proc/driver/musa/gpu{local_rank:02d}/status")
    if not p.exists():
        return "status_unavailable"
    try:
        lines = [
            ln.strip()
            for ln in p.read_text(errors="ignore").splitlines()
            if any(k in ln for k in ("Driver Status", "Firmware Status", "HWR Event", "Overall Utilisation"))
        ]
        return " | ".join(lines)
    except Exception as e:
        return f"status_err({e})"
