"""Layer 3: Bounded Credit Stream Pacer preventing MUSA_USERQ/MCCL queue-ahead deadlocks."""
from __future__ import annotations

import os
from collections import deque
from typing import TYPE_CHECKING

import torch

from ..utils.env import get_env

if TYPE_CHECKING:
    from .watchdog import CommWatchdog


class PacedStreamScheduler:
    """Bounded musaEvent credit ring for pacing MCCL submissions under MUSA_USERQ=1.

    Set ``credit_window=2, strict_sync=False`` (or ``COMMX_MUSA_CREDIT_WINDOW=2
    COMMX_MUSA_STRICT_SYNC=0``) for overlapped asynchronous pipelining without unbounded
    user-queue depth; keep ``strict_sync=True`` for deterministic serial pacing.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        credit_window: int | None = None,
        strict_sync: bool | None = None,
        use_dedicated_comm_stream: bool = False,
    ) -> None:
        self.device = device
        self.credit_window = max(
            1,
            int(get_env("CREDIT_WINDOW", "1")) if credit_window is None else int(credit_window),
        )
        default_ss = "1" if os.environ.get("MUSA_USERQ", "1") == "1" else "0"
        self.strict_sync = (get_env("STRICT_SYNC", default_ss) == "1") if strict_sync is None else bool(strict_sync)
        self.use_dedicated_comm_stream = bool(use_dedicated_comm_stream)

        max_conn = int(os.environ.get("MUSA_DEVICE_MAX_CONNECTIONS", "8"))
        if self.use_dedicated_comm_stream and max_conn < 2:
            raise RuntimeError(
                f"MUSA_DEVICE_MAX_CONNECTIONS={max_conn} < 2 is unsafe with dedicated comm_stream."
            )
        self.comm_stream = torch.musa.Stream(device) if self.use_dedicated_comm_stream else None
        self._credits: deque[torch.musa.Event] = deque()
        self.issued_ops = 0
        self.synced_ops = 0

    def active_stream(self, override: torch.musa.Stream | int | None = None) -> torch.musa.Stream | int:
        if override is not None:
            return override
        if self.comm_stream is not None:
            return self.comm_stream
        return torch.musa.current_stream(self.device)

    def before_issue(self, *, watchdog: CommWatchdog | None = None, phase: str = "") -> None:
        while len(self._credits) >= self.credit_window:
            ev = self._credits.popleft()
            ev.synchronize()
            self.synced_ops += 1
            if watchdog is not None:
                watchdog.beat(phase=phase)

    def after_issue(
        self,
        stream: torch.musa.Stream | int,
        *,
        watchdog: CommWatchdog | None = None,
        phase: str = "",
    ) -> torch.musa.Event | None:
        if isinstance(stream, int):
            self.issued_ops += 1
            if self.strict_sync:
                torch.musa.synchronize(self.device)
                self.synced_ops += 1
                if watchdog is not None:
                    watchdog.beat(phase=phase)
            return None
        ev = torch.musa.Event(enable_timing=False)
        ev.record(stream)
        self.issued_ops += 1
        if self.strict_sync:
            ev.synchronize()
            self.synced_ops += 1
            if watchdog is not None:
                watchdog.beat(phase=phase)
        else:
            self._credits.append(ev)
        return ev

    def drain(self, *, watchdog: CommWatchdog | None = None, phase: str = "drain") -> None:
        while self._credits:
            ev = self._credits.popleft()
            ev.synchronize()
            self.synced_ops += 1
        if watchdog is not None:
            watchdog.beat(phase=phase)
