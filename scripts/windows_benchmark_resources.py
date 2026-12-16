"""Process and host measurements for the portable CPU benchmark."""

import os
from pathlib import Path
import platform
import sys
from threading import Event, Lock, Thread
from time import perf_counter, process_time


MB = 1_000_000


def _psutil():
    try:
        import psutil
    except ImportError:
        return None
    return psutil


def _proc_kib(path, field):
    try:
        for row in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            if row.startswith(field + ":"):
                return int(row.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _windows_memory(*, total=False):
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes as w

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    if total:
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", w.DWORD), ("load", w.DWORD),
                        *[(name, ctypes.c_uint64) for name in
                          ("total", "available", "page_total", "page_available",
                           "virtual_total", "virtual_available", "virtual_extended")]]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
        return status.total if kernel.GlobalMemoryStatusEx(ctypes.byref(status)) else None

    class MemoryCounters(ctypes.Structure):
        _fields_ = [("length", w.DWORD), ("faults", w.DWORD),
                    *[(name, ctypes.c_size_t) for name in
                      ("peak_rss", "rss", "peak_paged", "paged", "peak_nonpaged", "nonpaged",
                       "pagefile", "peak_pagefile")]]
    counters = MemoryCounters()
    counters.length = ctypes.sizeof(counters)
    kernel.GetCurrentProcess.restype = w.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(MemoryCounters), w.DWORD]
    if kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.length):
        return counters.rss
    return None


def native_memory(*, total=False):
    """Return bytes from an OS API when psutil is unavailable."""
    system = platform.system()
    if system == "Windows":
        try:
            return _windows_memory(total=total)
        except (OSError, AttributeError):
            return None
    if system == "Linux":
        return (_proc_kib("/proc/meminfo", "MemTotal") if total else
                _proc_kib("/proc/self/status", "VmRSS"))
    return None


def cpu_model():
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as cpu_key:
                return winreg.QueryValueEx(cpu_key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
                key, _, value = line.partition(":")
                if key.strip() in {"model name", "Hardware"} and value.strip():
                    return value.strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def host_metadata():
    psutil = _psutil()
    total = None
    if psutil:
        try:
            total = psutil.virtual_memory().total
        except (OSError, psutil.Error):
            pass
    total = total or native_memory(total=True)
    return {
        "os": platform.platform(), "cpu_model": cpu_model(), "architecture": platform.machine(),
        "logical_core_count": os.cpu_count(), "total_ram_mb": round(total / MB, 2) if total else None,
        "python_version": platform.python_version(),
    }


class ProcessSamples:
    """Sample process counters in the worker. CPU means 100% per logical core."""

    def __init__(self, interval, max_memory_mb, abort):
        self.interval = interval
        self.limit = max_memory_mb
        self.abort = abort
        self.stop = Event()
        self.psutil = _psutil()
        self.process = None
        if self.psutil:
            try:
                self.process = self.psutil.Process()
            except (OSError, self.psutil.Error):
                pass
        self.peak_rss = None
        self.peak_cpu = 0.0
        self.first = self.last = None
        self.measurement_lock = Lock()
        self.thread = Thread(target=self._monitor, daemon=True)

    def _counters(self):
        rss, cpu = None, None
        if self.process is not None:
            try:
                rss = self.process.memory_info().rss
                counters = self.process.cpu_times()
                cpu = counters.user + counters.system
            except (OSError, self.psutil.Error):
                pass
        if rss is None:
            rss = native_memory()
        if rss is not None:
            self.peak_rss = max(self.peak_rss or 0, rss / MB)
        if self.limit is not None and (rss is None or rss / MB > self.limit):
            self.abort(rss / MB if rss is not None else None)
        # Windows Python 3.11's monotonic clock can repeat across short intervals.
        return perf_counter(), cpu, process_time()

    @staticmethod
    def _elapsed(left, right):
        seconds = right[0] - left[0]
        use_psutil = left[1] is not None and right[1] is not None
        cpu = right[1] - left[1] if use_psutil else right[2] - left[2]
        return seconds, max(0.0, cpu)

    def start(self):
        self._counters()
        self.thread.start()

    def begin_replay(self):
        with self.measurement_lock:
            self.first = self._counters()

    def _monitor(self):
        while not self.stop.wait(self.interval):
            with self.measurement_lock:
                sample = self._counters()
                if self.first is not None:
                    self._record(sample)

    def _record(self, sample):
        seconds, cpu = self._elapsed(self.last or self.first, sample)
        if seconds > 0:
            self.peak_cpu = max(self.peak_cpu, 100 * cpu / seconds)
        self.last = sample

    def finish_replay(self):
        with self.measurement_lock:
            sample = self._counters()
            # Exclude a tiny end-of-run interval from the peak calculation.
            if self.last is None or sample[0] - self.last[0] >= self.interval:
                self._record(sample)
            seconds, cpu = self._elapsed(self.first, sample)
            self.first = None
            return {"replay_wall_seconds": seconds, "process_cpu_seconds": cpu,
                    "peak_process_cpu_pct": max(self.peak_cpu, 100 * cpu / seconds) if seconds > 0 else None}

    def finish(self):
        self.close()
        self._counters()
        return self.peak_rss

    def close(self):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join()
