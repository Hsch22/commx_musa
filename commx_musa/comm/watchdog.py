"""Layer 4: Dual-Layer Watchdog (GIL-free C++ pthread + Python Forensic Monitor)."""
from __future__ import annotations

import ctypes
import faulthandler
import json
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

import torch

from ..utils.env import get_env
from ..utils.telemetry import read_compute_rail_ack_to, read_gpu_hw_status


class CommWatchdog:
    """Background async-error, monotonic heartbeat, and RoCE ack_to delta monitor.

    Combines a GIL-free C++ ``pthread`` watchdog (polls ``mcclCommGetAsyncError`` every 2s,
    writes an ``fsync``'d JSON record, triggers ``SIGUSR1``, and exits with code ``124`` even
    if Python is deadlocked in a C extension) with a Python monitor thread that appends full
    thread stack traces, HBM stats, GPU HWR counters, and compute-rail RoCE ``ack_to`` deltas.
    """

    def __init__(
        self,
        lib: ctypes.CDLL,
        comm_handle: ctypes.c_void_p | None,
        rank: int,
        world: int,
        local_rank: int,
        device: torch.device,
        *,
        timeout_sec: float | None = None,
        poll_sec: float | None = None,
        dump_dir: str | Path | None = None,
        abort_on_timeout: bool = True,
    ) -> None:
        self.lib = lib
        self.handle = comm_handle
        self.rank = rank
        self.world = world
        self.local_rank = local_rank
        self.device = device

        wd_env = (
            os.environ.get("COMMX_MUSA_WATCHDOG_SEC")
            or get_env("WATCHDOG_TIMEOUT_SEC", "300")
        )
        self.timeout_sec = float(wd_env) if timeout_sec is None else float(timeout_sec)
        self.poll_sec = float(get_env("WATCHDOG_POLL_SEC", "5.0")) if poll_sec is None else float(poll_sec)
        self.dump_dir = Path(dump_dir) if dump_dir is not None else None
        self.abort_on_timeout = bool(abort_on_timeout)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._armed = False
        self._last_beat = time.monotonic()
        self._state = {"step": 0, "microbatch": 0, "bucket": -1, "phase": "init"}
        self._baseline_ack = read_compute_rail_ack_to() if local_rank == 0 else {}
        self._last_ack_warn = dict(self._baseline_ack)
        self._thread: threading.Thread | None = None

        try:
            faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)
        except Exception:
            pass

    def start(self, *, armed: bool = True) -> None:
        if self.handle is not None and self.world > 1 and self.abort_on_timeout:
            dd = str(self.dump_dir).encode("utf-8") if self.dump_dir is not None else b""
            self.lib.commx_watchdog_start(self.handle, float(self.timeout_sec), dd, 1 if armed else 0)
        if self._thread is not None and self._thread.is_alive():
            return
        with self._lock:
            self._armed = armed
            self._last_beat = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"commx_wd_r{self.rank}", daemon=True)
        self._thread.start()

    def arm(self, armed: bool = True) -> None:
        with self._lock:
            self._armed = armed
            self._last_beat = time.monotonic()
        if self.handle is not None and self.world > 1:
            self.lib.commx_watchdog_arm(self.handle, 1 if armed else 0)

    def disarm(self) -> None:
        self.arm(False)

    def beat(
        self,
        *,
        step: int | None = None,
        microbatch: int | None = None,
        bucket: int | None = None,
        phase: str | None = None,
    ) -> None:
        with self._lock:
            self._last_beat = time.monotonic()
            if step is not None:
                self._state["step"] = int(step)
            if microbatch is not None:
                self._state["microbatch"] = int(microbatch)
            if bucket is not None:
                self._state["bucket"] = int(bucket)
            if phase is not None:
                self._state["phase"] = str(phase)
            st_s = self._state["step"]
            st_m = self._state["microbatch"]
            st_b = self._state["bucket"]
            st_p = self._state["phase"]
        if self.handle is not None and self.world > 1:
            self.lib.commx_watchdog_touch(
                self.handle, int(st_s), int(st_m), int(st_b), str(st_p).encode("utf-8")[:63]
            )

    def ack_to_delta(self) -> dict[str, int]:
        if self.local_rank != 0 or not self._baseline_ack:
            return {}
        cur = read_compute_rail_ack_to()
        return {k: v - self._baseline_ack.get(k, 0) for k, v in cur.items() if v > self._baseline_ack.get(k, 0)}

    def format_forensic_dump(self, reason: str) -> str:
        with self._lock:
            st = dict(self._state)
            idle_s = time.monotonic() - self._last_beat
        try:
            alloc_g = torch.musa.memory_allocated(self.device) / (1024 ** 3)
            resv_g = torch.musa.memory_reserved(self.device) / (1024 ** 3)
            peak_g = torch.musa.max_memory_allocated(self.device) / (1024 ** 3)
            mem_str = f"alloc={alloc_g:.2f}GiB resv={resv_g:.2f}GiB peak={peak_g:.2f}GiB"
        except Exception as e:
            mem_str = f"mem_err({e})"

        hw_str = read_gpu_hw_status(self.local_rank)
        header = json.dumps(
            {
                "event": "commx_watchdog_trip",
                "reason": reason,
                "rank": self.rank,
                "world": self.world,
                "local_rank": self.local_rank,
                "idle_seconds": round(idle_s, 2),
                "timeout_seconds": self.timeout_sec,
                "last_state": st,
                "hbm": mem_str,
                "gpu_hw": hw_str,
                "compute_rail_ack_to_delta": self.ack_to_delta(),
            },
            ensure_ascii=False,
        )

        frames = sys._current_frames()
        parts = [f"\n================ [MUSA-CommX WATCHDOG TRIP rank={self.rank}] ================", header]
        for tid, frame in frames.items():
            parts.append(f"--- Thread tid={tid} ---")
            parts.append("".join(traceback.format_stack(frame)))
        parts.append("============================================================================\n")
        return "\n".join(parts)

    def _run(self) -> None:
        while not self._stop.wait(self.poll_sec):
            if self.handle is not None and self.world > 1:
                ae = ctypes.c_int(0)
                rc = int(self.lib.commx_get_async_error(self.handle, ctypes.byref(ae)))
                if rc != 0 or ae.value != 0:
                    self._trip(f"mccl_async_error(rc={rc}, async_err={ae.value})")
                    return

            if self.local_rank == 0 and self._baseline_ack:
                cur = read_compute_rail_ack_to()
                for rail, val in cur.items():
                    if val > self._last_ack_warn.get(rail, 0):
                        print(
                            json.dumps(
                                {
                                    "event": "commx_roce_ack_timeout_warn",
                                    "rank": self.rank,
                                    "rail": rail,
                                    "delta": val - self._baseline_ack.get(rail, 0),
                                    "total": val,
                                }
                            ),
                            file=sys.stderr,
                            flush=True,
                        )
                        self._last_ack_warn[rail] = val

            with self._lock:
                armed = self._armed
                idle_s = time.monotonic() - self._last_beat
            if armed and self.timeout_sec > 0 and idle_s > self.timeout_sec:
                self._trip(f"heartbeat_timeout({idle_s:.1f}s>{self.timeout_sec:.1f}s)")
                return

    def _trip(self, reason: str) -> None:
        report = self.format_forensic_dump(reason)
        try:
            sys.stderr.write(report)
            sys.stderr.flush()
        except Exception:
            pass
        if self.dump_dir is not None:
            try:
                self.dump_dir.mkdir(parents=True, exist_ok=True)
                dp = self.dump_dir / f"watchdog_dump_rank{self.rank:03d}.log"
                with open(dp, "w") as f:
                    f.write(report)
                    f.flush()
                    os.fsync(f.fileno())
            except Exception:
                pass
        if self.abort_on_timeout:
            os._exit(124)

    def stop(self) -> None:
        if self.handle is not None and self.world > 1:
            try:
                self.lib.commx_watchdog_stop(self.handle)
            except Exception:
                pass
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
