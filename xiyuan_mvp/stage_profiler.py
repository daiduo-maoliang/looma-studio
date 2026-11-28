"""Small process-level stage measurements (MiB, not Python heap estimates)."""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from contextlib import contextmanager
from typing import Iterator

_MIB = 1024 ** 2


if sys.platform == "win32":
    from ctypes import wintypes

    class _Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage")]

    _process = ctypes.WinDLL("kernel32", use_last_error=True).GetCurrentProcess
    _process.restype = wintypes.HANDLE
    _info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    _info.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
    _info.restype = wintypes.BOOL

    def _memory() -> tuple[float, float]:
        counters = _Counters(cb=ctypes.sizeof(_Counters))
        if not _info(_process(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.WorkingSetSize / _MIB, counters.PeakWorkingSetSize / _MIB

elif sys.platform.startswith("linux"):
    import os
    import resource

    _PAGE_MIB = os.sysconf("SC_PAGE_SIZE") / _MIB

    def _memory() -> tuple[float, float]:
        with open("/proc/self/statm", encoding="ascii") as stat:
            current = int(stat.read().split()[1]) * _PAGE_MIB
        return current, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

else:
    def _memory() -> tuple[float, float]:
        raise NotImplementedError("working-set profiling requires Windows or Linux")


class StageProfiler:
    """Collect wall-clock and RSS records even if the stage raises an exception.

    peak_rss_mib uses sampled working set plus the kernel's exact high-water
    mark *only if it increased during this stage*. An unchanged lifetime
    high-water mark must not be attributed to an unrelated subsequent stage.
    A short peak below an earlier lifetime maximum can escape the sampler.
    """

    def __init__(self, interval_ms: float = 5.0) -> None:
        if not 0 < interval_ms <= 1000:
            raise ValueError("interval_ms must be in (0, 1000]")
        self.interval_ms = interval_ms
        self.records: list[dict[str, str | float]] = []

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        before, old_peak = _memory()
        observed = before
        stop = threading.Event()

        def sample() -> None:
            nonlocal observed
            while not stop.wait(self.interval_ms / 1000):
                observed = max(observed, _memory()[0])

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            elapsed = (time.perf_counter_ns() - start) / 1e6
            after, high = _memory()
            stop.set()
            sampler.join()
            peak = max(observed, after, high if high > old_peak else before)
            self.records.append(dict(name=name, elapsed_ms=elapsed, start_rss_mib=before,
                                     peak_rss_mib=peak, process_peak_rss_mib=high,
                                     incremental_rss_mib=peak-before))
