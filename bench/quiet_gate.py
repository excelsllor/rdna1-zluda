#!/usr/bin/env python3
"""quiet_gate.py -- run an A/B benchmark only in quiet windows and throw away
rounds contaminated by somebody else using the machine.

Why
---
The user works on this PC while benchmarks run. Measured on this box, animated
wallpaper + Chrome + DWM + thermal drift swing llama-bench numbers by +-20% and
produce phantom wins (load-order alone was worth +-10 ms).  Masking CUs is not a
fix: VRAM is not partitioned with the CUs and 40%-of-card numbers do not transfer
to the full card.  The honest approach is a *paired* A/B inside one window plus
rejection of contaminated rounds.

What it does
------------
1. Waits for a quiet window: foreign GPU load < --gpu-max (2%) and CPU < --cpu-max
   (10%) sustained for --window seconds (5).
2. Runs an alternating series base / cand / base / cand ... so that whatever
   external noise remains hits both sides alike.
3. Monitors the load *during* every run; a round with a contaminated run is
   marked invalid and the whole round is repeated (bounded by --max-attempts).
4. Writes a JSON report: per round time, foreign_gpu_pct, cpu_pct, valid; overall
   median of valid rounds, the candidate/base ratio with a confidence interval,
   and how many runs were thrown away.

"Foreign" GPU load is the sum of every ``\\GPU Engine(pid_*)\\Utilization
Percentage`` instance whose PID is not us and not one of our children.  CPU is
``\\Processor(_Total)\\% Processor Time`` (psutil when available).

Everything here is read-only monitoring; the wrapped command is whatever you
put after ``--``.  ``--dry-run`` never launches it, ``--self-test`` exercises
parser/aggregator/gate logic on synthetic data.

Examples
--------
    # typical wrap
    py -3.11 bench/quiet_gate.py --rounds 3 --pairs 2 -- \
        llama-bench -m model.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 1

    # A/B where only the candidate gets an extra flag
    py -3.11 bench/quiet_gate.py --cand-args "-fa 1" -- \
        llama-bench -m model.gguf -ngl 99 -p 512 -n 128 -r 1

    # A/B where the sides differ by an env var (e.g. patched DLL directory)
    py -3.11 bench/quiet_gate.py \
        --base-env "ZLUDA_DLL_DIR=D:\\builds\\stock" \
        --cand-env "ZLUDA_DLL_DIR=D:\\builds\\patched" \
        -- llama-bench -m model.gguf -ngl 99 -p 512 -n 128 -r 1

    # no command launched, just look at the plan and the current load
    py -3.11 bench/quiet_gate.py --dry-run --rounds 3 --pairs 2

    # parser/aggregator self-check (no GPU, no command)
    py -3.11 bench/quiet_gate.py --self-test --verbose

    # inspect a saved log with the real parser
    py -3.11 bench/quiet_gate.py --parse-log bench/q4kt/sweep.txt

Exit codes: 0 all rounds valid, 3 never got a quiet window, 4 some rounds were
thrown away, 5 no usable measurements, 2 usage/setup error.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import platform
import random
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

try:
    import psutil  # type: ignore
except Exception:  # pragma: no cover - psutil is optional by design
    psutil = None

try:
    import ctypes
    import ctypes.wintypes as wt

    _CTYPES_OK = True
except Exception:  # pragma: no cover - non-Windows
    ctypes = None  # type: ignore
    wt = None  # type: ignore
    _CTYPES_OK = False


SCHEMA = "quiet_gate/1"
HERE = Path(__file__).resolve().parent
DEFAULT_REPORT_DIR = HERE / "quiet_gate" / "reports"

# Defaults straight from the task: 2% foreign GPU, 10% CPU, 5 s of quiet.
DEFAULT_ROUNDS = 3
DEFAULT_PAIRS = 2
DEFAULT_GPU_MAX = 2.0
DEFAULT_CPU_MAX = 10.0
DEFAULT_WINDOW = 5.0
DEFAULT_POLL = 0.25
DEFAULT_WAIT_TIMEOUT = 900.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_MAX_BAD_FRAC = 0.10
DEFAULT_SPIKE_MULT = 4.0
DEFAULT_RUN_TIMEOUT = 1800.0
CAPTURE_LIMIT = 8 * 1024 * 1024  # keep the tail of very chatty commands

GPU_COUNTER = r"\GPU Engine(*)\Utilization Percentage"
CPU_COUNTER = r"\Processor(_Total)\% Processor Time"
GPU_MEM_COUNTER = r"\GPU Adapter Memory(*)\Dedicated Usage"
THERMAL_COUNTER = r"\Thermal Zone Information(*)\Temperature"


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _pctl(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile without pulling in numpy."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    idx = int(round(q * (len(ordered) - 1)))
    idx = max(0, min(len(ordered) - 1, idx))
    return float(ordered[idx])


@dataclass
class Stats:
    """Summary of a load series (one run or one round)."""

    n: int = 0
    mean: float | None = None
    max: float | None = None
    p95: float | None = None
    min: float | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "mean": _r(self.mean, 3),
            "max": _r(self.max, 3),
            "p95": _r(self.p95, 3),
            "min": _r(self.min, 3),
        }


def _r(value: float | None, ndigits: int) -> float | None:
    return None if value is None else round(float(value), ndigits)


def summarize(values: Sequence[float | None]) -> Stats:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return Stats()
    return Stats(
        n=len(vals),
        mean=statistics.fmean(vals),
        max=max(vals),
        p95=_pctl(vals, 0.95),
        min=min(vals),
    )


# --------------------------------------------------------------------------- #
# PDH (Windows performance counters) through ctypes
#
# Get-Counter via PowerShell costs ~0.5 s per call, which is useless for sampling
# *during* a 1 s run.  PdhGetFormattedCounterArrayW gives us every instance of
# \GPU Engine(*)\Utilization Percentage in one call in ~2 ms.
#
# Two gotchas found the hard way on this machine:
#   * lpdwBufferSize is in bytes and also covers the instance-name strings, so
#     387 GPU Engine instances need 60958 bytes, not 387*24.  Allocating
#     count*sizeof(item) overwrites the heap (exit 0xC0000374).
#   * PdhAddEnglishCounterW works for the wildcard path, so no locale-dependent
#     counter names are needed.
# --------------------------------------------------------------------------- #

PDH_FMT_DOUBLE = 0x00000200
PDH_MORE_DATA = 0x800007D2
PDH_NO_INSTANCE = 0x800007D1

if _CTYPES_OK:

    class _PdhValueUnion(ctypes.Union):  # type: ignore[misc]
        _fields_ = [
            ("longValue", wt.LONG),
            ("doubleValue", ctypes.c_double),
            ("largeValue", ctypes.c_longlong),
            ("AnsiStringValue", ctypes.c_char_p),
            ("WideStringValue", wt.LPWSTR),
        ]

    class PdhFmtCounterValue(ctypes.Structure):  # type: ignore[misc]
        _fields_ = [("CStatus", wt.DWORD), ("u", _PdhValueUnion)]

    class PdhFmtCounterValueItem(ctypes.Structure):  # type: ignore[misc]
        _fields_ = [("szName", wt.LPWSTR), ("FmtValue", PdhFmtCounterValue)]


class PdhError(RuntimeError):
    pass


def _u32(value: int) -> int:
    return int(value) & 0xFFFFFFFF


class _PdhApi:
    """Thin, argument-typed wrapper around pdh.dll (created once)."""

    _instance: "_PdhApi | None" = None

    def __init__(self) -> None:
        if not _CTYPES_OK:
            raise PdhError("ctypes/wintypes unavailable (not Windows?)")
        self.dll = ctypes.WinDLL("pdh.dll")
        d = self.dll
        d.PdhOpenQueryW.argtypes = [wt.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
        d.PdhOpenQueryW.restype = wt.LONG
        d.PdhAddEnglishCounterW.argtypes = [
            ctypes.c_void_p,
            wt.LPCWSTR,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        d.PdhAddEnglishCounterW.restype = wt.LONG
        d.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
        d.PdhCollectQueryData.restype = wt.LONG
        d.PdhGetFormattedCounterArrayW.argtypes = [
            ctypes.c_void_p,
            wt.DWORD,
            ctypes.POINTER(wt.DWORD),
            ctypes.POINTER(wt.DWORD),
            ctypes.c_void_p,
        ]
        d.PdhGetFormattedCounterArrayW.restype = wt.LONG
        d.PdhGetFormattedCounterValue.argtypes = [
            ctypes.c_void_p,
            wt.DWORD,
            ctypes.POINTER(wt.DWORD),
            ctypes.c_void_p,
        ]
        d.PdhGetFormattedCounterValue.restype = wt.LONG
        d.PdhCloseQuery.argtypes = [ctypes.c_void_p]
        d.PdhCloseQuery.restype = wt.LONG

    @classmethod
    def get(cls) -> "_PdhApi":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance


class PdhArrayCounter:
    """Wildcard counter: every instance, as (instance_name, cooked_value)."""

    def __init__(self, path: str, fmt: int = PDH_FMT_DOUBLE) -> None:
        self.path = path
        self.fmt = fmt
        api = _PdhApi.get()
        self._api = api
        self._query = ctypes.c_void_p()
        rc = _u32(api.dll.PdhOpenQueryW(None, 0, ctypes.byref(self._query)))
        if rc:
            raise PdhError(f"PdhOpenQueryW 0x{rc:08X}")
        self._counter = ctypes.c_void_p()
        rc = _u32(
            api.dll.PdhAddEnglishCounterW(
                self._query, path, 0, ctypes.byref(self._counter)
            )
        )
        if rc:
            api.dll.PdhCloseQuery(self._query)
            raise PdhError(f"PdhAddEnglishCounterW({path}) 0x{rc:08X}")
        self._buf: Any = None
        # Two collects so rate-like counters have an interval to average over.
        api.dll.PdhCollectQueryData(self._query)
        time.sleep(0.15)
        api.dll.PdhCollectQueryData(self._query)

    def read(self) -> list[tuple[str, float]]:
        api = self._api
        api.dll.PdhCollectQueryData(self._query)
        size = wt.DWORD(0)
        count = wt.DWORD(0)
        rc = _u32(
            api.dll.PdhGetFormattedCounterArrayW(
                self._counter, self.fmt, ctypes.byref(size), ctypes.byref(count), None
            )
        )
        if rc == PDH_NO_INSTANCE:
            return []
        if rc != PDH_MORE_DATA:
            raise PdhError(f"PdhGetFormattedCounterArrayW(first) 0x{rc:08X}")
        if size.value == 0 or count.value == 0:
            return []
        if self._buf is None or len(self._buf) < size.value:
            # NB: size includes the instance-name strings, so allocate exactly.
            self._buf = ctypes.create_string_buffer(size.value)
        size.value = len(self._buf)
        rc = _u32(
            api.dll.PdhGetFormattedCounterArrayW(
                self._counter,
                self.fmt,
                ctypes.byref(size),
                ctypes.byref(count),
                self._buf,
            )
        )
        if rc:
            raise PdhError(f"PdhGetFormattedCounterArrayW(fill) 0x{rc:08X}")
        items = ctypes.cast(self._buf, ctypes.POINTER(PdhFmtCounterValueItem))
        out: list[tuple[str, float]] = []
        for i in range(count.value):
            item = items[i]
            if item.FmtValue.CStatus not in (0x00000000, 0x00000001):
                continue
            out.append((item.szName or "", float(item.FmtValue.u.doubleValue)))
        return out

    def close(self) -> None:
        try:
            self._api.dll.PdhCloseQuery(self._query)
        except Exception:
            pass


class PdhScalarCounter:
    """Single-instance counter, e.g. \\Processor(_Total)\\% Processor Time."""

    def __init__(self, path: str, fmt: int = PDH_FMT_DOUBLE) -> None:
        self.path = path
        self.fmt = fmt
        api = _PdhApi.get()
        self._api = api
        self._query = ctypes.c_void_p()
        rc = _u32(api.dll.PdhOpenQueryW(None, 0, ctypes.byref(self._query)))
        if rc:
            raise PdhError(f"PdhOpenQueryW 0x{rc:08X}")
        self._counter = ctypes.c_void_p()
        rc = _u32(
            api.dll.PdhAddEnglishCounterW(
                self._query, path, 0, ctypes.byref(self._counter)
            )
        )
        if rc:
            api.dll.PdhCloseQuery(self._query)
            raise PdhError(f"PdhAddEnglishCounterW({path}) 0x{rc:08X}")
        api.dll.PdhCollectQueryData(self._query)
        time.sleep(0.15)
        api.dll.PdhCollectQueryData(self._query)

    def read(self) -> float | None:
        api = self._api
        api.dll.PdhCollectQueryData(self._query)
        ctype = wt.DWORD(0)
        value = PdhFmtCounterValue()
        rc = _u32(
            api.dll.PdhGetFormattedCounterValue(
                self._counter, self.fmt, ctypes.byref(ctype), ctypes.byref(value)
            )
        )
        if rc or value.CStatus not in (0x00000000, 0x00000001):
            return None
        return float(value.u.doubleValue)

    def close(self) -> None:
        try:
            self._api.dll.PdhCloseQuery(self._query)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# load sampling
# --------------------------------------------------------------------------- #


@dataclass
class Load:
    wall: float
    foreign_gpu_pct: float | None
    total_gpu_pct: float | None
    cpu_pct: float | None
    foreign_cpu_pct: float | None
    gpu_instances: int = 0
    gpu_owned_pct: float | None = None
    gpu_by_pid: dict[int, float] = field(default_factory=dict)
    gpu_by_luid: dict[str, float] = field(default_factory=dict)
    gpu_unparsed: int = 0
    vram_used_mb: float | None = None
    thermal_zone_raw: list[float] = field(default_factory=list)

    def quiet(self, gpu_max: float, cpu_max: float) -> bool:
        if self.foreign_gpu_pct is not None and self.foreign_gpu_pct > gpu_max:
            return False
        if self.cpu_pct is not None and self.cpu_pct > cpu_max:
            return False
        return True

    def lean_json(self) -> dict[str, Any]:
        return {
            "foreign_gpu_pct": _r(self.foreign_gpu_pct, 3),
            "cpu_pct": _r(self.cpu_pct, 3),
            "foreign_cpu_pct": _r(self.foreign_cpu_pct, 3),
            "vram_used_mb": _r(self.vram_used_mb, 1),
        }


class GpuEngineSampler:
    """Sum of all GPU Engine utilization instances except our own processes."""

    _PID_RE = re.compile(r"pid_(\d+)_", re.IGNORECASE)
    _LUID_RE = re.compile(r"luid_0x[0-9a-fA-F]+_0x([0-9a-fA-F]+)_", re.IGNORECASE)

    def __init__(self, ignore_pids: Iterable[int] = ()) -> None:
        self.counter = PdhArrayCounter(GPU_COUNTER)
        self.ignore_pids = set(int(p) for p in ignore_pids)

    def sample(self, owned: set[int]) -> dict[str, Any]:
        items = self.counter.read()
        by_pid: dict[int, float] = {}
        by_luid: dict[str, float] = {}
        unparsed = 0
        owned_sum = 0.0
        total = 0.0
        excluded = owned | self.ignore_pids
        for name, value in items:
            total += value
            m = self._PID_RE.search(name)
            if m:
                pid = int(m.group(1))
                by_pid[pid] = by_pid.get(pid, 0.0) + value
                if pid in excluded:
                    owned_sum += value
            else:
                unparsed += 1
                owned_sum += 0.0
            lm = self._LUID_RE.search(name)
            adapter = lm.group(1).lower() if lm else "?"
            by_luid[adapter] = by_luid.get(adapter, 0.0) + value
        return {
            "instances": len(items),
            "total": total,
            "owned": owned_sum,
            "foreign": max(0.0, total - owned_sum),
            "by_pid": by_pid,
            "by_luid": by_luid,
            "unparsed": unparsed,
        }

    def close(self) -> None:
        self.counter.close()


class CpuSampler:
    """Total CPU utilisation, psutil first, PDH as the fallback."""

    def __init__(self, backend: str = "auto") -> None:
        self.backend = "none"
        self.counter: PdhScalarCounter | None = None
        self._warn: list[str] = []
        if backend in ("auto", "psutil") and psutil is not None:
            self.backend = "psutil"
            psutil.cpu_percent(interval=None)  # prime
            return
        if backend in ("auto", "pdh"):
            try:
                self.counter = PdhScalarCounter(CPU_COUNTER)
                self.backend = "pdh"
                return
            except PdhError as exc:
                self._warn.append(f"pdh cpu counter unavailable: {exc}")
        if backend == "psutil":
            self._warn.append("psutil requested but not installed")
        self.backend = "none"

    def sample(self) -> float | None:
        if self.backend == "psutil":
            assert psutil is not None
            return float(psutil.cpu_percent(interval=None))
        if self.backend == "pdh" and self.counter is not None:
            return self.counter.read()
        return None

    def close(self) -> None:
        if self.counter is not None:
            self.counter.close()


def cpu_pct_from_delta(delta_cpu_s: float, span_s: float, ncpu: int) -> float | None:
    """CPU seconds burned over a wall-clock span, as % of the whole machine."""
    if span_s <= 0 or ncpu <= 0:
        return None
    return 100.0 * max(0.0, delta_cpu_s) / (span_s * ncpu)


class OwnedProcesses:
    """Our pid + descendants (+ whatever runs our bench executable).

    This is what keeps the wrapped benchmark from being blamed for its own GPU
    time: \\GPU Engine instances are per PID and the child is one of ours.
    """

    def __init__(self, exe_names: Iterable[str] = (), extra_pids: Iterable[int] = ()) -> None:
        self.exe_names = {str(n).lower() for n in exe_names if n}
        for name in list(self.exe_names):
            if not name.endswith(".exe"):
                self.exe_names.add(name + ".exe")
        self.extra_pids = set(int(p) for p in extra_pids)
        self._prev: dict[int, tuple[float, float]] = {}
        self._last_wall: float | None = None
        self._name_hits: set[int] = set()
        self._last_name_scan = 0.0

    def _name_scan(self, now: float) -> None:
        if not self.exe_names or psutil is None:
            return
        if now - self._last_name_scan < 3.0:
            return
        self._last_name_scan = now
        hits: set[int] = set()
        try:
            for proc in psutil.process_iter(["pid", "name"]):
                name = (proc.info.get("name") or "").lower()
                if name in self.exe_names:
                    hits.add(int(proc.info["pid"]))
        except Exception:
            return
        self._name_hits = hits

    def refresh(self, now: float | None = None) -> set[int]:
        now = time.monotonic() if now is None else now
        owned: set[int] = {os.getpid()} | self.extra_pids
        if psutil is not None:
            try:
                me = psutil.Process()
                owned.add(me.pid)
                for child in me.children(recursive=True):
                    owned.add(int(child.pid))
            except Exception:
                pass
            self._name_scan(now)
            owned |= self._name_hits
        return owned

    def cpu_pct(self, owned: set[int]) -> float | None:
        """CPU% of our own process tree, normalised to the whole machine."""
        if psutil is None:
            return None
        ncpu = psutil.cpu_count() or 1
        now = time.monotonic()
        current: dict[int, tuple[float, float]] = {}
        total_delta = 0.0
        for pid in owned:
            try:
                times = psutil.Process(pid).cpu_times()
            except Exception:
                continue
            cpu_s = float(times.user + times.system)
            current[pid] = (now, cpu_s)
            prev = self._prev.get(pid)
            if prev is not None and now > prev[0]:
                total_delta += max(0.0, cpu_s - prev[1])
        self._prev = current
        span = None if self._last_wall is None else now - self._last_wall
        self._last_wall = now
        if span is None:
            return None
        return cpu_pct_from_delta(total_delta, span, ncpu)


class LoadProbe:
    """One sample of everything the gate cares about."""

    def __init__(
        self,
        gpu_backend: str = "auto",
        cpu_backend: str = "auto",
        ignore_pids: Iterable[int] = (),
        exe_names: Iterable[str] = (),
        env_every: float = 1.0,
    ) -> None:
        self.notes: list[str] = []
        self.gpu: GpuEngineSampler | None = None
        if gpu_backend in ("auto", "pdh"):
            try:
                self.gpu = GpuEngineSampler(ignore_pids=ignore_pids)
            except PdhError as exc:
                self.notes.append(f"GPU counters unavailable ({exc}); CPU-only gate")
        self.cpu = CpuSampler(cpu_backend)
        self.notes.extend(self.cpu._warn)
        self.owned = OwnedProcesses(exe_names=exe_names, extra_pids=ignore_pids)
        self._vram: PdhArrayCounter | None = None
        self._thermal: PdhArrayCounter | None = None
        self._env_every = env_every
        self._next_env = 0.0
        self._env_sample: tuple[float | None, list[float]] = (None, [])
        try:
            self._vram = PdhArrayCounter(GPU_MEM_COUNTER)
        except PdhError:
            self.notes.append("GPU Adapter Memory counter unavailable (no VRAM context)")
        try:
            self._thermal = PdhArrayCounter(THERMAL_COUNTER)
        except PdhError:
            self.notes.append("Thermal Zone counter unavailable")
        # prime psutil CPU so the first sample is not 0.0
        self.cpu.sample()

    def sample(self) -> Load:
        owned = self.owned.refresh()
        wall = time.time()
        gpu = {"instances": 0, "total": None, "owned": None, "foreign": None,
               "by_pid": {}, "by_luid": {}, "unparsed": 0}
        if self.gpu is not None:
            try:
                gpu = self.gpu.sample(owned)
            except PdhError as exc:
                self.notes.append(f"GPU sample failed: {exc}")
                self.gpu = None
        cpu_total = self.cpu.sample()
        owned_cpu = self.owned.cpu_pct(owned)
        foreign_cpu = None
        if cpu_total is not None:
            foreign_cpu = cpu_total - (owned_cpu or 0.0)
            if foreign_cpu < 0.0:
                foreign_cpu = 0.0
        now = time.monotonic()
        vram_mb, thermal = self._env_sample
        if now >= self._next_env:
            self._next_env = now + self._env_every
            if self._vram is not None:
                try:
                    total = sum(v for _, v in self._vram.read())
                    vram_mb = total / (1024.0 * 1024.0)
                except PdhError:
                    self._vram = None
            if self._thermal is not None:
                try:
                    thermal = sorted(v for _, v in self._thermal.read())
                except PdhError:
                    self._thermal = None
            self._env_sample = (vram_mb, thermal)
        return Load(
            wall=wall,
            foreign_gpu_pct=gpu["foreign"],
            total_gpu_pct=gpu["total"],
            cpu_pct=cpu_total,
            foreign_cpu_pct=foreign_cpu,
            gpu_instances=int(gpu["instances"]),
            gpu_owned_pct=gpu["owned"],
            gpu_by_pid=dict(gpu["by_pid"]),
            gpu_by_luid=dict(gpu["by_luid"]),
            gpu_unparsed=int(gpu["unparsed"]),
            vram_used_mb=vram_mb,
            thermal_zone_raw=list(thermal),
        )

    def close(self) -> None:
        for obj in (self.gpu, self.cpu, self._vram, self._thermal):
            try:
                if obj is not None:
                    obj.close()
            except Exception:
                pass


# --------------------------------------------------------------------------- #
# quiet-window gate
# --------------------------------------------------------------------------- #


@dataclass
class WaitResult:
    ok: bool
    waited_s: float
    samples: int
    last: Load | None
    reason: str = ""


def wait_for_quiet(
    probe: LoadProbe,
    *,
    window_s: float,
    poll_s: float,
    gpu_max: float,
    cpu_max: float,
    timeout_s: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    on_sample: Callable[[Load], None] | None = None,
) -> WaitResult:
    """Block until load has been quiet for ``window_s`` seconds, or timeout."""
    start = clock()
    quiet_since: float | None = None
    samples = 0
    last: Load | None = None
    while True:
        last = probe.sample()
        samples += 1
        if on_sample is not None:
            on_sample(last)
        now = clock()
        if last.quiet(gpu_max, cpu_max):
            if quiet_since is None:
                quiet_since = now
            if now - quiet_since >= window_s:
                return WaitResult(True, now - start, samples, last)
        else:
            quiet_since = None
        if now - start >= timeout_s:
            return WaitResult(
                False,
                now - start,
                samples,
                last,
                reason="timeout waiting for a quiet window",
            )
        sleep(poll_s)


@dataclass
class RunVerdict:
    valid: bool
    reason: str
    bad_frac: float
    gpu_checked: bool
    gpu_stats: Stats
    cpu_stats: Stats
    foreign_cpu_stats: Stats
    samples: int


def judge_run(
    loads: Sequence[Load],
    *,
    gpu_max: float,
    cpu_max: float,
    max_bad_frac: float,
    spike_mult: float,
    gpu_checked: bool,
) -> RunVerdict:
    """Was this run measured while the machine was quiet enough?"""
    gpu_vals = [l.foreign_gpu_pct for l in loads if l.foreign_gpu_pct is not None]
    cpu_vals = [l.cpu_pct for l in loads if l.cpu_pct is not None]
    fc_vals = [l.foreign_cpu_pct for l in loads if l.foreign_cpu_pct is not None]
    gpu_stats = summarize(gpu_vals)
    cpu_stats = summarize(cpu_vals)
    fc_stats = summarize(fc_vals)
    if not loads:
        return RunVerdict(False, "no load samples", 1.0, gpu_checked, gpu_stats,
                          cpu_stats, fc_stats, 0)
    bad = 0
    reasons: list[str] = []
    for load in loads:
        dirty = False
        if gpu_checked and load.foreign_gpu_pct is not None and load.foreign_gpu_pct > gpu_max:
            dirty = True
        if load.foreign_cpu_pct is not None and load.foreign_cpu_pct > cpu_max:
            dirty = True
        elif load.cpu_pct is not None and load.foreign_cpu_pct is None and load.cpu_pct > cpu_max:
            dirty = True
        if dirty:
            bad += 1
    bad_frac = bad / len(loads)
    if bad_frac > max_bad_frac:
        reasons.append(f"foreign load over threshold in {bad}/{len(loads)} samples")
    if (
        gpu_checked
        and gpu_stats.max is not None
        and spike_mult > 0
        and gpu_stats.max > gpu_max * spike_mult
    ):
        reasons.append(f"gross GPU spike {gpu_stats.max:.1f}% > {gpu_max * spike_mult:.1f}%")
    if cpu_stats.max is not None and cpu_stats.max > cpu_max * spike_mult:
        reasons.append(f"gross CPU spike {cpu_stats.max:.1f}%")
    valid = not reasons
    return RunVerdict(
        valid,
        "; ".join(reasons) if reasons else "ok",
        bad_frac,
        gpu_checked,
        gpu_stats,
        cpu_stats,
        fc_stats,
        len(loads),
    )


# --------------------------------------------------------------------------- #
# llama-bench output parsing
#
# Real formats found in this repo (all three were checked, not invented):
#
#  1. full llama-bench table (bench/q4k_kernel/logs/sq_base.log, agent20_llama.log):
#     | model | size | params | backend | ngl | fa | test | t/s |
#     | gemma 2B Q4_K - Medium | 1.39 GiB | 2.51 B | ROCm | 99 | 0 | pp512 | 817.33 ± 18.51 |
#  2. compact rows (bench/q4kt/sweep.txt), section label above them:
#     === BASE_Q4K
#                  tg128 |        143.10 ± 1.70 |
#  3. runner summary lines (bench/q4kt/final.log, UTF-16LE with BOM):
#     round=1 base           pp512=819.30 ± 15.65       tg128=142.37 ± 1.95
#
# Deliberately NOT parsed: "RESULT tag=... pp512=1.39+-2.51" lines.  In
# bench/q4k_kernel/logs/sq_base.log those numbers are size/params, i.e. the
# runner printed the wrong fields, and "BENCH ... (sd_within=..., n=5)" lines
# carry no ±.  Both are runner metadata, not llama-bench rows.
# --------------------------------------------------------------------------- #

TEST_RE = re.compile(r"^(pp|tg|pg)\d+$", re.IGNORECASE)
_NUM = r"[-+]?\d+(?:[.,]\d+)?"
CELL_RE = re.compile(rf"(?P<mean>{_NUM})\s*(?:±\s*(?P<std>{_NUM}))?")
KV_RE = re.compile(rf"\b(?P<test>(?:pp|tg|pg)\d+)\s*=\s*(?P<mean>{_NUM})\s*±\s*(?P<std>{_NUM})", re.IGNORECASE)
LABEL_RE = re.compile(r"^[=#]{2,}\s*(?P<label>.+?)\s*[=#]*$")
RUN_RE = re.compile(r"^---\s*run\s*(?P<run>\d+)\s*$", re.IGNORECASE)
_SEP_CELL_RE = re.compile(r"^[-:]+$")


@dataclass
class BenchRecord:
    test: str
    mean: float
    std: float | None
    label: str | None
    line_no: int
    raw: str

    def to_json(self) -> dict[str, Any]:
        return {
            "test": self.test,
            "mean": self.mean,
            "std": self.std,
            "label": self.label,
            "line_no": self.line_no,
        }


def _num(text: str) -> float:
    return float(text.replace(",", "."))


def _normalise(text: str) -> str:
    """Repair the common mojibake for the ± sign, leave everything else alone.

    On this box a cp437 console turns ± (U+00B1) into ▒ (U+2592), so saved logs
    can contain either.  Everything else is parsed as-is.
    """
    return text.replace("\u2592", "\u00b1")


def _decode_bytes(raw: bytes) -> str:
    if raw.startswith(b"\xff\xfe"):
        return raw.decode("utf-16-le", errors="replace")[1:] if False else raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace")
    if b"\x00" in raw[:400]:
        # UTF-16 without BOM (happens with some redirects)
        try:
            return raw.decode("utf-16-le", errors="replace")
        except Exception:
            pass
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1251", errors="replace")


def read_text_auto(path: str | os.PathLike[str]) -> str:
    return _decode_bytes(Path(path).read_bytes())


def _kv_label(line: str, first_match_start: int) -> str | None:
    prefix = line[:first_match_start].strip()
    prefix = re.sub(r"^round\s*=\s*\d+\s*", "", prefix, flags=re.IGNORECASE).strip()
    return prefix or None


def parse_bench_text(text: str, default_label: str | None = None) -> list[BenchRecord]:
    text = _normalise(text)
    records: list[BenchRecord] = []
    label = default_label
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        m = LABEL_RE.match(line)
        if m:
            label = m.group("label").strip() or label
            continue
        if RUN_RE.match(line):
            continue
        # --- runner summary: round=1 base pp512=819.30 ± 15.65 tg128=... ---
        if "|" not in line:
            kvs = list(KV_RE.finditer(line))
            if kvs:
                kv_label = _kv_label(line, kvs[0].start())
                for kv in kvs:
                    records.append(
                        BenchRecord(
                            test=kv.group("test").lower(),
                            mean=_num(kv.group("mean")),
                            std=_num(kv.group("std")),
                            label=kv_label or label,
                            line_no=lineno,
                            raw=line[:200],
                        )
                    )
                continue
        # --- table row (full or compact) ---
        if "|" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 2:
                continue
            test_idx = None
            for i, cell in enumerate(cells):
                if TEST_RE.match(cell):
                    test_idx = i
                    break
            if test_idx is None:
                continue
            if test_idx + 1 >= len(cells):
                continue
            value_cell = cells[test_idx + 1]  # t/s follows the test column
            if _SEP_CELL_RE.match(value_cell):
                continue
            vm = CELL_RE.search(value_cell)
            if not vm:
                continue
            try:
                mean = _num(vm.group("mean"))
                std = _num(vm.group("std")) if vm.group("std") else None
            except ValueError:
                continue
            if not (0.0 < mean < 1e7):
                continue
            records.append(
                BenchRecord(
                    test=cells[test_idx].lower(),
                    mean=mean,
                    std=std,
                    label=label,
                    line_no=lineno,
                    raw=line[:200],
                )
            )
    return records


def parse_bench_file(path: str | os.PathLike[str]) -> list[BenchRecord]:
    return parse_bench_text(read_text_auto(path))


def group_records(records: Sequence[BenchRecord]) -> dict[str, list[BenchRecord]]:
    grouped: dict[str, list[BenchRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.test, []).append(rec)
    return grouped


# --------------------------------------------------------------------------- #
# pairing, medians and the ratio CI
# --------------------------------------------------------------------------- #


@dataclass
class SideSummary:
    n: int
    median: float | None
    sd: float | None
    ci95: tuple[float, float] | None
    min: float | None
    max: float | None
    values: list[float]

    def to_json(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "median": _r(self.median, 4),
            "sd": _r(self.sd, 4),
            "ci95": [_r(self.ci95[0], 4), _r(self.ci95[1], 4)] if self.ci95 else None,
            "min": _r(self.min, 4),
            "max": _r(self.max, 4),
            "values": [_r(v, 4) for v in self.values],
        }


def _bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[Sequence[float]], float],
    *,
    iterations: int = 4000,
    seed: int = 20261201,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    n = len(values)
    draws: list[float] = []
    for _ in range(iterations):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        draws.append(statistic(sample))
    draws.sort()
    lo = draws[int(alpha / 2 * (len(draws) - 1))]
    hi = draws[int((1 - alpha / 2) * (len(draws) - 1))]
    return (lo, hi)


def _side_summary(values: Sequence[float], seed: int) -> SideSummary:
    vals = [float(v) for v in values]
    if not vals:
        return SideSummary(0, None, None, None, None, None, [])
    med = statistics.median(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    ci = _bootstrap_ci(vals, statistics.median, seed=seed)
    return SideSummary(len(vals), med, sd, ci, min(vals), max(vals), vals)


def _ratio_of_medians(pairs: Sequence[tuple[float, float]]) -> float:
    bases = [b for b, _ in pairs]
    cands = [c for _, c in pairs]
    b = statistics.median(bases)
    c = statistics.median(cands)
    if not b:
        return float("nan")
    return c / b


def aggregate_test(
    pairs: Sequence[tuple[float, float]],
    *,
    seed: int = 20261201,
    iterations: int = 4000,
) -> dict[str, Any]:
    """pairs = [(base_value, cand_value), ...] one entry per measured pair."""
    finite = [
        (float(b), float(c))
        for b, c in pairs
        if b is not None and c is not None and math.isfinite(b) and math.isfinite(c) and b > 0
    ]
    base = _side_summary([b for b, _ in finite], seed)
    cand = _side_summary([c for _, c in finite], seed + 1)
    if len(finite) < 1 or base.median is None or cand.median is None:
        return {
            "n_pairs": len(finite),
            "base": base.to_json(),
            "cand": cand.to_json(),
            "ratio": None,
        }
    ratio = cand.median / base.median
    ci = _bootstrap_ci(
        finite,
        lambda s: _ratio_of_medians([(p[0], p[1]) for p in s]),
        iterations=iterations,
        seed=seed + 2,
    )
    pair_ratios = [c / b for b, c in finite]
    return {
        "n_pairs": len(finite),
        "base": base.to_json(),
        "cand": cand.to_json(),
        "ratio": {
            "value": _r(ratio, 5),
            "ci95": [_r(ci[0], 5), _r(ci[1], 5)] if ci else None,
            "percent_change": _r((ratio - 1.0) * 100.0, 3),
            "pair_ratio_median": _r(statistics.median(pair_ratios), 5),
            "pair_ratios": [_r(v, 5) for v in pair_ratios],
            "n_pairs": len(finite),
        },
    }


# --------------------------------------------------------------------------- #
# series planning
# --------------------------------------------------------------------------- #


@dataclass
class Slot:
    side: int  # 0 = base, 1 = cand
    pair: int

    def tag(self, tags: Sequence[str]) -> str:
        return tags[self.side]


def build_plan(rounds: int, pairs: int) -> list[list[Slot]]:
    """One round = `pairs` pairs, strictly base/cand alternating inside a pair.

    b c | b c ...  -- so drift inside a round hits both sides equally.
    """
    return [
        [Slot(side, pair) for pair in range(1, pairs + 1) for side in (0, 1)]
        for _ in range(rounds)
    ]


# --------------------------------------------------------------------------- #
# running the wrapped command
# --------------------------------------------------------------------------- #


@dataclass
class Side:
    tag: str
    argv: list[str]
    env: dict[str, str]

    def to_json(self) -> dict[str, Any]:
        return {"tag": self.tag, "argv": self.argv, "env_overrides": {
            k: v for k, v in self.env.items() if os.environ.get(k) != v
        }}


@dataclass
class RunResult:
    side: str
    round_idx: int
    pair_idx: int
    attempt: int
    started_utc: str
    elapsed_s: float
    returncode: int | None
    valid: bool
    reason: str
    records: dict[str, tuple[float, float | None]] = field(default_factory=dict)
    row_counts: dict[str, int] = field(default_factory=dict)
    loads: list[Load] = field(default_factory=list)
    verdict: RunVerdict | None = None
    stdout_tail: str = ""
    accepted: bool = False
    stdout_truncated: bool = False

    def to_json(self) -> dict[str, Any]:
        v = self.verdict
        return {
            "side": self.side,
            "round": self.round_idx,
            "pair": self.pair_idx,
            "attempt": self.attempt,
            "started_utc": self.started_utc,
            "elapsed_s": _r(self.elapsed_s, 2),
            "returncode": self.returncode,
            "valid": self.valid,
            "accepted": self.accepted,
            "reason": self.reason,
            "records": {
                test: {"mean": _r(mean, 4), "std": _r(std, 4), "rows": self.row_counts.get(test, 1)}
                for test, (mean, std) in sorted(self.records.items())
            },
            "foreign_gpu_pct": v.gpu_stats.to_json() if v else {},
            "cpu_pct": v.cpu_stats.to_json() if v else {},
            "foreign_cpu_pct": v.foreign_cpu_stats.to_json() if v else {},
            "bad_frac": _r(v.bad_frac, 4) if v else None,
            "bad_samples": int(round(v.bad_frac * len(self.loads))) if v else 0,
            "samples": len(self.loads),
            "thermal_zone_raw": sorted({round(x, 1) for l in self.loads for x in l.thermal_zone_raw}),
            "stdout_truncated": self.stdout_truncated,
            "stdout_tail": self.stdout_tail,
        }


class QuietWindowTimeout(RuntimeError):
    pass


@dataclass
class GateConfig:
    rounds: int = DEFAULT_ROUNDS
    pairs: int = DEFAULT_PAIRS
    gpu_max: float = DEFAULT_GPU_MAX
    cpu_max: float = DEFAULT_CPU_MAX
    gpu_max_run: float | None = None
    cpu_max_run: float | None = None
    window_s: float = DEFAULT_WINDOW
    poll_s: float = DEFAULT_POLL
    wait_timeout_s: float = DEFAULT_WAIT_TIMEOUT
    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    max_bad_frac: float = DEFAULT_MAX_BAD_FRAC
    spike_mult: float = DEFAULT_SPIKE_MULT
    run_timeout_s: float = DEFAULT_RUN_TIMEOUT
    tests: list[str] = field(default_factory=list)
    seed: int = 20261201

    @property
    def gpu_run(self) -> float:
        return self.gpu_max if self.gpu_max_run is None else self.gpu_max_run

    @property
    def cpu_run(self) -> float:
        return self.cpu_max if self.cpu_max_run is None else self.cpu_max_run


class Gate:
    """Wait for quiet, run the series, drop contaminated rounds."""

    def __init__(
        self,
        cfg: GateConfig,
        sides: Sequence[Side],
        probe: LoadProbe,
        *,
        runner: Callable[[Side, int, int, int], RunResult] | None = None,
        log: Callable[[str], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = cfg
        self.sides = list(sides)
        self.probe = probe
        self._runner = runner or self._run_command
        self.log = log or (lambda msg: None)
        self.sleep = sleep
        self.clock = clock
        self.plan = build_plan(cfg.rounds, cfg.pairs)
        self.rounds: list[dict[str, Any]] = []
        self.totals = {"attempts": 0, "dropped_runs": 0, "invalid_runs": 0,
                       "valid_rounds": 0, "invalid_rounds": 0, "waited_s": 0.0}
        self.aborted: str | None = None
        self.quiet_waits: list[dict[str, Any]] = []
        self._accepted: list[RunResult] = []

    # -- one command execution ------------------------------------------- #
    def _run_command(self, side: Side, round_idx: int, pair_idx: int, attempt: int) -> RunResult:
        started = self.clock()
        started_iso = utc_now()
        try:
            proc = subprocess.Popen(
                side.argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=side.env,
                cwd=None,
            )
        except OSError as exc:
            return RunResult(side.tag, round_idx, pair_idx, attempt, started_iso, 0.0,
                             None, False, f"spawn_failed: {exc}")
        chunks: list[bytes] = []
        captured = [0]
        truncated = [False]

        def _drain() -> None:
            try:
                assert proc.stdout is not None
                while True:
                    chunk = proc.stdout.read(8192)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    captured[0] += len(chunk)
                    # keep the tail, that is where llama-bench prints the table
                    while captured[0] > CAPTURE_LIMIT and len(chunks) > 1:
                        captured[0] -= len(chunks.pop(0))
                        truncated[0] = True
            except Exception:
                pass

        reader = threading.Thread(target=_drain, daemon=True)
        reader.start()
        loads: list[Load] = []
        timed_out = False
        rc: int | None = None
        while True:
            loads.append(self.probe.sample())
            remaining = self.cfg.run_timeout_s - (self.clock() - started)
            if remaining <= 0:
                timed_out = True
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    rc = proc.wait(timeout=10)
                except Exception:
                    rc = None
                break
            try:
                rc = proc.wait(timeout=min(self.cfg.poll_s, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
        reader.join(timeout=5.0)
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass
        loads.append(self.probe.sample())
        elapsed = self.clock() - started
        text = _decode_bytes(b"".join(chunks))
        records_raw = parse_bench_text(text)
        grouped = group_records(records_raw)
        records: dict[str, tuple[float, float | None]] = {}
        row_counts: dict[str, int] = {}
        for test, recs in grouped.items():
            means = [r.mean for r in recs]
            stds = [r.std for r in recs if r.std is not None]
            records[test] = (
                statistics.median(means),
                statistics.median(stds) if stds else None,
            )
            row_counts[test] = len(recs)
        gpu_checked = any(l.foreign_gpu_pct is not None for l in loads)
        verdict = judge_run(
            loads,
            gpu_max=self.cfg.gpu_run,
            cpu_max=self.cfg.cpu_run,
            max_bad_frac=self.cfg.max_bad_frac,
            spike_mult=self.cfg.spike_mult,
            gpu_checked=gpu_checked,
        )
        reason = verdict.reason
        valid = True
        if timed_out:
            valid, reason = False, f"timeout after {self.cfg.run_timeout_s:.0f}s"
        elif rc != 0:
            valid, reason = False, f"exit code {rc}"
        elif not records:
            valid, reason = False, "no parseable llama-bench rows"
        elif not verdict.valid:
            valid, reason = False, verdict.reason
        return RunResult(
            side=side.tag,
            round_idx=round_idx,
            pair_idx=pair_idx,
            attempt=attempt,
            started_utc=started_iso,
            elapsed_s=elapsed,
            returncode=rc,
            valid=valid,
            reason=reason,
            records=records,
            row_counts=row_counts,
            loads=loads,
            verdict=verdict,
            stdout_tail=text[-500:],
            stdout_truncated=truncated[0],
        )

    # -- quiet gate -------------------------------------------------------- #
    def _wait(self, round_idx: int, attempt: int) -> None:
        result = wait_for_quiet(
            self.probe,
            window_s=self.cfg.window_s,
            poll_s=self.cfg.poll_s,
            gpu_max=self.cfg.gpu_max,
            cpu_max=self.cfg.cpu_max,
            timeout_s=self.cfg.wait_timeout_s,
            clock=self.clock,
            sleep=self.sleep,
        )
        self.totals["waited_s"] += result.waited_s
        entry = {
            "round": round_idx,
            "attempt": attempt,
            "ok": result.ok,
            "waited_s": _r(result.waited_s, 2),
            "samples": result.samples,
            "last": result.last.lean_json() if result.last else None,
            "reason": result.reason,
        }
        self.quiet_waits.append(entry)
        if result.last is not None:
            gpu = result.last.foreign_gpu_pct
            cpu = result.last.cpu_pct
            self.log(
                f"  quiet gate: {result.waited_s:5.1f}s / {result.samples} samples  "
                f"foreign_gpu={'-' if gpu is None else f'{gpu:.1f}'}%  "
                f"cpu={'-' if cpu is None else f'{cpu:.1f}'}%  -> "
                f"{'QUIET' if result.ok else 'GAVE UP'}"
            )
        if not result.ok:
            self.aborted = result.reason
            raise QuietWindowTimeout(result.reason)

    # -- the series -------------------------------------------------------- #
    def run(self) -> None:
        for round_idx, slots in enumerate(self.plan, 1):
            round_runs: list[RunResult] = []
            attempts_used = 0
            accepted = False
            for attempt in range(1, self.cfg.max_attempts + 1):
                attempts_used = attempt
                try:
                    self._wait(round_idx, attempt)
                except QuietWindowTimeout:
                    break
                attempt_runs: list[RunResult] = []
                for slot in slots:
                    side = self.sides[slot.side]
                    result = self._runner(side, round_idx, slot.pair, attempt)
                    self.totals["attempts"] += 1
                    attempt_runs.append(result)
                    v = result.verdict
                    gpu_max = v.gpu_stats.max if v else None
                    cpu_max = v.cpu_stats.max if v else None
                    self.log(
                        f"  round {round_idx}/{self.cfg.rounds} try {attempt} "
                        f"{side.tag:<4} pair {slot.pair}  "
                        f"{result.elapsed_s:6.1f}s  "
                        f"gpu_max={'-' if gpu_max is None else f'{gpu_max:.1f}'}%  "
                        f"cpu={'-' if cpu_max is None else f'{cpu_max:.0f}'}%  "
                        f"{'ok' if result.valid else 'VOID: ' + result.reason}"
                    )
                round_runs.extend(attempt_runs)
                if all(r.valid for r in attempt_runs):
                    for r in attempt_runs:
                        r.accepted = True
                        self._accepted.append(r)
                    accepted = True
                    break
                # A single dirty run voids the whole round: the whole pair block
                # is repeated, so a retried round never mixes old and new noise.
                self.totals["dropped_runs"] += len(attempt_runs)
                self.totals["invalid_runs"] += sum(1 for r in attempt_runs if not r.valid)
                if attempt == self.cfg.max_attempts:
                    self.log(f"  round {round_idx}: giving up after {attempt} attempts")
            loads = [l for r in round_runs for l in r.loads]
            entry = {
                "round": round_idx,
                "valid": accepted,
                "attempts_used": attempts_used,
                "runs": [r.to_json() for r in round_runs],
                "dropped_runs": sum(1 for r in round_runs if not r.accepted),
                "load": {
                    "foreign_gpu_pct": summarize([l.foreign_gpu_pct for l in loads]).to_json(),
                    "cpu_pct": summarize([l.cpu_pct for l in loads]).to_json(),
                    "foreign_cpu_pct": summarize([l.foreign_cpu_pct for l in loads]).to_json(),
                    "samples": len(loads),
                },
                "reason": "ok" if accepted else (
                    self.aborted or (
                        "all attempts contaminated" if round_runs else "no attempt completed"
                    )
                ),
            }
            self.rounds.append(entry)
            if accepted:
                self.totals["valid_rounds"] += 1
            else:
                self.totals["invalid_rounds"] += 1
            if self.aborted:
                break

    # -- results ----------------------------------------------------------- #
    def accepted_runs(self) -> list[RunResult]:
        return list(self._accepted)

    def results(self) -> dict[str, Any]:
        """Per-test median/ratio/CI built only from accepted rounds."""
        runs = self.accepted_runs()
        by_pair: dict[tuple[int, int], dict[str, tuple[float, float | None]]] = {}
        for run in runs:
            key = (run.round_idx, run.pair_idx)
            by_pair.setdefault(key, {})[run.side] = run.records  # type: ignore[assignment]
        tests = sorted({test for run in runs for test in run.records})
        wanted = self.cfg.tests or tests
        wanted = [t.lower() for t in wanted]
        out: dict[str, Any] = {}
        base_tag = self.sides[0].tag
        cand_tag = self.sides[1].tag
        for test in wanted:
            pairs: list[tuple[float, float]] = []
            missing = 0
            for key in sorted(by_pair):
                sides = by_pair[key]
                if base_tag not in sides or cand_tag not in sides:
                    missing += 1
                    continue
                b = sides[base_tag].get(test)
                c = sides[cand_tag].get(test)
                if b is None or c is None:
                    missing += 1
                    continue
                pairs.append((b[0], c[0]))
            agg = aggregate_test(pairs, seed=self.cfg.seed)
            agg["test"] = test
            agg["unpaired"] = missing
            agg["n_rounds"] = sum(
                1 for e in self.rounds if e["valid"] and any(
                    r.get("accepted") for r in e["runs"]
                )
            )
            agg["dropped_runs"] = self.totals["dropped_runs"]
            agg["attempts"] = self.totals["attempts"]
            out[test] = agg
        return out


# --------------------------------------------------------------------------- #
# console formatting
# --------------------------------------------------------------------------- #


def _fmt_err(value: float | None) -> str:
    """Match the usual llama-bench look: 11.5 / 1.7 / 0.38 / 0.008."""
    if value is None:
        return "n/a"
    if abs(value) >= 1.0:
        return f"{value:.1f}"
    if abs(value) >= 0.1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def _fmt_mean(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def format_test_line(test: str, agg: dict[str, Any]) -> str:
    base = agg.get("base") or {}
    cand = agg.get("cand") or {}
    ratio = agg.get("ratio") or {}
    base_ci = base.get("ci95")
    cand_ci = cand.get("ci95")
    ratio_ci = ratio.get("ci95")

    def half(ci: Sequence[float] | None, med: float | None) -> float | None:
        if not ci or med is None:
            return None
        return (ci[1] - ci[0]) / 2.0

    b_err = half(base_ci, base.get("median"))
    c_err = half(cand_ci, cand.get("median"))
    r_err = half(ratio_ci, ratio.get("value"))
    dropped = agg.get("dropped_runs", 0)
    attempts = agg.get("attempts", 0)
    if ratio.get("value") is None:
        ratio_part = "ratio n/a ± n/a"
    else:
        ratio_part = f"ratio {ratio['value']:.3f} ± {_fmt_err(r_err)}"
    return (
        f"{test}: base {_fmt_mean(base.get('median'))} ± {_fmt_err(b_err)} | "
        f"cand {_fmt_mean(cand.get('median'))} ± {_fmt_err(c_err)} | "
        f"{ratio_part} | dropped {dropped}/{attempts}"
    )


def print_parse_log(path: str, *, as_json: bool = False) -> int:
    records = parse_bench_file(path)
    grouped = group_records(records)
    if as_json:
        print(json.dumps([r.to_json() for r in records], indent=2, ensure_ascii=False))
        return 0
    print(f"{path}: {len(records)} records, tests: {', '.join(sorted(grouped)) or '-'}")
    for test in sorted(grouped):
        for rec in grouped[test]:
            label = f"[{rec.label}] " if rec.label else ""
            std = f" ± {rec.std:.2f}" if rec.std is not None else ""
            print(f"  {label}{test:<8} {rec.mean:10.2f}{std:<10}  line {rec.line_no}")
    return 0 if records else 5


# --------------------------------------------------------------------------- #
# dry run
# --------------------------------------------------------------------------- #


def dry_run(cfg: GateConfig, sides: Sequence[Side], probe: LoadProbe, out: Callable[[str], None]) -> int:
    plan = build_plan(cfg.rounds, cfg.pairs)
    tags = [s.tag for s in sides] if sides else ["base", "cand"]
    out("quiet_gate dry-run -- nothing is executed, only monitoring")
    npairs = cfg.rounds * cfg.pairs
    out(f"plan: rounds={cfg.rounds} pairs={cfg.pairs} -> "
        f"{npairs} pair{'s' if npairs != 1 else ''} / {npairs * 2} runs "
        f"({npairs} {tags[0]}, {npairs} {tags[-1]})")
    for i, slots in enumerate(plan, 1):
        out(f"  round {i}: " + ", ".join(s.tag(tags) for s in slots))
    for side in sides:
        out(f"  {side.tag}: {subprocess.list2cmdline(side.argv)}")
    n = max(1, min(8, int(math.ceil(cfg.window_s / max(cfg.poll_s, 0.05)))))
    out(f"monitoring {n} samples at {cfg.poll_s:.2f}s:")
    loads: list[Load] = []
    for _ in range(n):
        load = probe.sample()
        loads.append(load)
        gpu = load.foreign_gpu_pct
        cpu = load.cpu_pct
        flag = "quiet" if load.quiet(cfg.gpu_max, cfg.cpu_max) else "BUSY"
        out(
            f"  foreign_gpu={'  n/a' if gpu is None else f'{gpu:5.1f}%':>6}  "
            f"(total {('n/a' if load.total_gpu_pct is None else f'{load.total_gpu_pct:.1f}')}%, "
            f"instances {load.gpu_instances})  "
            f"cpu={('n/a' if cpu is None else f'{cpu:4.1f}%'):>6}  "
            f"vram={('n/a' if load.vram_used_mb is None else f'{load.vram_used_mb:.0f}MB'):>8}  {flag}"
        )
        if load.gpu_by_pid:
            top = sorted(load.gpu_by_pid.items(), key=lambda kv: -kv[1])[:3]
            owners = ", ".join(f"pid {pid} {pct:.1f}%" for pid, pct in top if pct > 0.01)
            if owners:
                out(f"    top GPU users: {owners}")
        time.sleep(cfg.poll_s)
    quiet_now = all(l.quiet(cfg.gpu_max, cfg.cpu_max) for l in loads)
    out(f"thresholds: foreign_gpu <= {cfg.gpu_max:.1f}% and cpu <= {cfg.cpu_max:.1f}% "
        f"for {cfg.window_s:.1f}s")
    out(f"quiet window satisfiable now: {'YES' if quiet_now else 'NO'} "
        f"({sum(1 for l in loads if l.quiet(cfg.gpu_max, cfg.cpu_max))}/{len(loads)} samples quiet)")
    for note in probe.notes:
        out(f"note: {note}")
    return 0


# --------------------------------------------------------------------------- #
# self-test
# --------------------------------------------------------------------------- #


class _Cases:
    def __init__(self, verbose: bool) -> None:
        self.verbose = verbose
        self.ok = 0
        self.failed: list[tuple[str, str]] = []
        self.skipped: list[tuple[str, str]] = []
        self.dropped_note: list[str] = []

    def run(self, name: str, fn: Callable[[], str | None]) -> None:
        try:
            note = fn()
        except AssertionError as exc:
            self.failed.append((name, str(exc)))
            print(f"[FAIL] {name}: {exc}")
            return
        except Exception as exc:  # noqa: BLE001 - a self-test must not die
            self.failed.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
            return
        self.ok += 1
        if note:
            self.dropped_note.append(f"{name}: {note}")
        print(f"[ok]   {name}{('  -- ' + note) if (note and self.verbose) else ''}")

    def skip(self, name: str, why: str) -> None:
        self.skipped.append((name, why))
        print(f"[skip] {name}: {why}")


def _approx(got: float, want: float, tol: float, what: str) -> None:
    if not (abs(got - want) <= tol):
        raise AssertionError(f"{what}: got {got!r}, want {want!r} ± {tol!r}")


def _eq(got: Any, want: Any, what: str) -> None:
    if got != want:
        raise AssertionError(f"{what}: got {got!r}, want {want!r}")


class _FakeProbe:
    """Scripted Load source for gate tests; no PDH, no GPU."""

    def __init__(self, loads: Sequence[Load]) -> None:
        self.loads = list(loads)
        self.i = 0
        self.notes: list[str] = []

    def sample(self) -> Load:
        load = self.loads[min(self.i, len(self.loads) - 1)]
        self.i += 1
        return load


def _fake_load(gpu: float | None, cpu: float | None, foreign_cpu: float | None = None) -> Load:
    return Load(
        wall=time.time(),
        foreign_gpu_pct=gpu,
        total_gpu_pct=gpu,
        cpu_pct=cpu,
        foreign_cpu_pct=cpu if foreign_cpu is None else foreign_cpu,
    )


def _scripted_runner(script: Sequence[tuple[bool, dict[str, float]]]):
    """Return a runner callable that hands out scripted (valid, records) results."""
    state = {"i": 0}

    def _runner(side: Side, round_idx: int, pair_idx: int, attempt: int) -> RunResult:
        valid, records = script[state["i"] % len(script)]
        state["i"] += 1
        verdict = RunVerdict(
            valid=valid,
            reason="ok" if valid else "foreign load over threshold in 3/3 samples",
            bad_frac=0.0 if valid else 1.0,
            gpu_checked=True,
            gpu_stats=summarize([0.4] if valid else [21.0]),
            cpu_stats=summarize([4.0] if valid else [38.0]),
            foreign_cpu_stats=summarize([3.9] if valid else [37.0]),
            samples=3,
        )
        return RunResult(
            side=side.tag,
            round_idx=round_idx,
            pair_idx=pair_idx,
            attempt=attempt,
            started_utc=utc_now(),
            elapsed_s=1.0,
            returncode=0,
            valid=valid,
            reason=verdict.reason,
            records={k: (v, 0.5) for k, v in records.items()},
            row_counts={k: 1 for k in records},
            loads=[_fake_load(0.4, 4.0)],
            verdict=verdict,
        )

    return _runner


def _fake_side(tag: str) -> Side:
    return Side(tag=tag, argv=["echo", tag], env=dict(os.environ))


def self_test(verbose: bool = False) -> int:
    cases = _Cases(verbose)

    # ---------------- parser ------------------------------------------- #
    def real_sweep() -> str:
        path = HERE / "q4kt" / "sweep.txt"
        if not path.exists():
            cases.skip("parser/real-sweep", f"{path} missing")
            return ""
        recs = parse_bench_file(path)
        labels = {r.label for r in recs}
        _eq(len(recs), 45, "record count")
        _eq(len(labels), 5, "label count")
        base_tg = [r for r in recs if r.label == "BASE_Q4K" and r.test == "tg128"]
        _eq(len(base_tg), 1, "BASE_Q4K tg128 rows")
        _approx(base_tg[0].mean, 143.10, 1e-9, "BASE_Q4K tg128")
        _approx(base_tg[0].std or 0.0, 1.70, 1e-9, "BASE_Q4K tg128 std")
        _eq(base_tg[0].line_no, 11, "BASE_Q4K tg128 line")
        return f"{len(recs)} rows / {len(labels)} labels, BASE_Q4K tg128={base_tg[0].mean:.2f}"

    def real_final_log_utf16() -> str:
        path = HERE / "q4kt" / "final.log"
        if not path.exists():
            cases.skip("parser/real-final-log", f"{path} missing")
            return ""
        raw = path.read_bytes()
        _eq(raw[:2], b"\xff\xfe", "final.log must be UTF-16LE with BOM")
        recs = parse_bench_file(path)
        _eq(len(recs), 18, "record count")
        labels = sorted({r.label for r in recs})
        _eq(labels, [".T-all-no-te", ".T-gateup", "base"], "labels")
        row = [r for r in recs if r.label == "base" and r.test == "tg128" and r.line_no == 2][0]
        _approx(row.mean, 142.37, 1e-9, "round=1 base tg128")
        _approx(row.std or 0.0, 1.95, 1e-9, "round=1 base tg128 std")
        _eq(any(r.test == "pp512" for r in recs), True, "pp512 present")
        return f"{len(recs)} rows, labels={labels}"

    def real_gen_log_not_a_table() -> str:
        path = HERE / "q4k_kernel" / "logs" / "gen_final.txt"
        if not path.exists():
            cases.skip("parser/real-gen-log", f"{path} missing")
            return ""
        recs = parse_bench_file(path)
        _eq(recs, [], "generation output must yield no records")
        return "0 records, no exception"

    def real_full_table() -> str:
        path = HERE / "q4k_kernel" / "logs" / "sq_base.log"
        if not path.exists():
            cases.skip("parser/real-full-table", f"{path} missing")
            return ""
        recs = parse_bench_file(path)
        _eq(len(recs), 4, "record count (2 runs x pp512/tg128)")
        pp = [r for r in recs if r.test == "pp512"]
        _eq(len(pp), 2, "pp512 rows")
        _approx(pp[0].mean, 817.33, 1e-9, "first pp512")
        tg = [r for r in recs if r.test == "tg128"]
        _approx(tg[0].mean, 143.48, 1e-9, "first tg128")
        _eq(tg[0].label.startswith("base"), True, "header label captured")
        # runner metadata with the swapped-fields bug must not leak in
        _eq(any(r.mean < 5.0 for r in recs), False, "RESULT pp512=1.39+-2.51 must be ignored")
        return f"{len(recs)} rows, pp512={pp[0].mean:.2f}, tg128={tg[0].mean:.2f}"

    def real_agent20() -> str:
        path = HERE / "results" / "agent-tests-20261129" / "agent20_llama.log"
        if not path.exists():
            cases.skip("parser/real-agent20", f"{path} missing")
            return ""
        recs = parse_bench_file(path)
        _eq([r.test for r in recs], ["pp64", "tg8"], "tests")
        _approx(recs[0].mean, 1070.57, 1e-9, "pp64")
        _approx(recs[1].mean, 25.70, 1e-9, "tg8")
        return f"pp64={recs[0].mean:.2f}, tg8={recs[1].mean:.2f}"

    def synthetic_full_table() -> str:
        text = (
            "\n"
            "ggml_cuda_init: found 1 CUDA devices\n"
            "| model | size | params | backend | ngl | fa | test | t/s |\n"
            "| ----- | ---: | -----: | ------- | --: | --: | ---: | ---: |\n"
            "| qwen2 1B F16 | 1.17 GiB | 630.17 M | CUDA | 99 | 1 | pp512 | 819.17 ± 11.46 |\n"
            "| qwen2 1B F16 | 1.17 GiB | 630.17 M | CUDA | 99 | 1 | tg128 | 152.10 ± 2.85 |\n"
        )
        recs = parse_bench_text(text)
        _eq([r.test for r in recs], ["pp512", "tg128"], "tests")
        _approx(recs[0].mean, 819.17, 1e-9, "pp512 mean")
        _approx(recs[0].std or 0.0, 11.46, 1e-9, "pp512 std")
        _approx(recs[1].mean, 152.10, 1e-9, "tg128 mean")
        return "2 rows"

    def compact_rows_and_labels() -> str:
        text = (
            "=== BASE\n"
            "            pp512 |       819.17 ± 11.46 |\n"
            "            tg128 |        143.10 ± 1.70 |\n"
            "=== CAND\n"
            "            tg128 |        152.10 ± 2.85 |\n"
        )
        recs = parse_bench_text(text)
        _eq([(r.label, r.test) for r in recs], [("BASE", "pp512"), ("BASE", "tg128"), ("CAND", "tg128")],
            "label/test pairs")
        return "3 rows / 2 labels"

    def mojibake_pm() -> str:
        text = "            tg128 |        143.10 \u2592 1.70 |\n"
        recs = parse_bench_text(text)
        _eq(len(recs), 1, "one row")
        _approx(recs[0].mean, 143.10, 1e-9, "mean")
        _approx(recs[0].std or 0.0, 1.70, 1e-9, "std")
        text2 = "            tg128 |        143.10 \u00b1 1.70 |\n"
        recs2 = parse_bench_text(text2)
        _eq(len(recs2), 1, "one row (real ±)")
        return "▒ and ± both accepted"

    def decimal_comma() -> str:
        text = "            tg128 |        143,10 ± 1,70 |\n"
        recs = parse_bench_text(text)
        _eq(len(recs), 1, "one row")
        _approx(recs[0].mean, 143.10, 1e-9, "mean")
        return "comma decimals accepted"

    def headers_only() -> str:
        text = (
            "| model | size | params | backend | ngl | fa | test | t/s |\n"
            "| ----- | ---: | -----: | ------- | --: | --: | ---: | ---: |\n"
        )
        _eq(parse_bench_text(text), [], "header only")
        return "0 rows"

    def negative_result_line() -> str:
        text = "RESULT tag=base q4=1x2 q6=1x2 run=1 pp512=1.39+-2.51 tg128=1.39+-2.51\n"
        _eq(parse_bench_text(text), [], "RESULT lines are runner metadata")
        bench = "BENCH tag=ab run=1 tg128=139.91 (sd_within=2.33, n=5) pp512=819.25\n"
        _eq(parse_bench_text(bench), [], "BENCH lines carry no ±")
        return "2 metadata lines ignored"

    cases.run("parser/real-sweep", real_sweep)
    cases.run("parser/real-final-log-utf16", real_final_log_utf16)
    cases.run("parser/real-gen-log-is-not-a-table", real_gen_log_not_a_table)
    cases.run("parser/real-full-table", real_full_table)
    cases.run("parser/real-agent20", real_agent20)
    cases.run("parser/synthetic-full-table", synthetic_full_table)
    cases.run("parser/compact-rows-and-labels", compact_rows_and_labels)
    cases.run("parser/mojibake-pm", mojibake_pm)
    cases.run("parser/decimal-comma", decimal_comma)
    cases.run("parser/headers-only", headers_only)
    cases.run("parser/negative-metadata-lines", negative_result_line)

    # ---------------- aggregator ---------------------------------------- #
    def clean_pairs_ratio() -> str:
        # true ratio 1.06
        pairs = [(143.0, 151.6), (144.0, 152.6), (142.5, 151.1),
                 (143.5, 152.1), (143.2, 151.8), (144.2, 152.8)]
        agg = aggregate_test(pairs)
        _approx(agg["ratio"]["value"], 1.06, 0.005, "ratio")
        lo, hi = agg["ratio"]["ci95"]
        _eq(lo <= 1.06 <= hi, True, "CI contains the truth")
        _eq(agg["n_pairs"], 6, "pair count")
        return f"ratio={agg['ratio']['value']:.4f} ci=[{lo:.4f},{hi:.4f}]"

    def median_is_robust() -> str:
        pairs = [(143.0, 151.6), (143.0, 151.6), (143.0, 151.6),
                 (300.0, 318.0), (143.0, 151.6)]
        agg = aggregate_test(pairs)
        _approx(agg["base"]["median"], 143.0, 1e-9, "median ignores the outlier")
        _approx(agg["ratio"]["value"], 1.06, 0.001, "ratio stays 1.06")
        _eq(agg["base"]["max"], 300.0, "outlier still reported in max")
        return f"median={agg['base']['median']:.1f} max={agg['base']['max']:.1f}"

    def single_pair_ci() -> str:
        agg = aggregate_test([(143.0, 151.6)])
        _approx(agg["ratio"]["value"], 1.0601, 0.001, "ratio")
        _eq(agg["ratio"]["ci95"], None, "no CI from a single pair")
        _eq(agg["base"]["ci95"], None, "no CI from a single sample")
        return "ratio kept, CI reported as n/a"

    def empty_and_unpaired() -> str:
        agg = aggregate_test([])
        _eq(agg["ratio"], None, "no pairs -> no ratio")
        _eq(agg["n_pairs"], 0, "zero pairs")
        return "degrades gracefully"

    cases.run("aggregate/clean-pairs", clean_pairs_ratio)
    cases.run("aggregate/median-robust", median_is_robust)
    cases.run("aggregate/single-pair-no-ci", single_pair_ci)
    cases.run("aggregate/empty", empty_and_unpaired)

    # ---------------- plan ---------------------------------------------- #
    def plan_shape() -> str:
        plan = build_plan(3, 2)
        _eq(len(plan), 3, "rounds")
        _eq([s.tag(["base", "cand"]) for s in plan[0]], ["base", "cand", "base", "cand"],
            "alternating inside a round")
        _eq(len(plan[0]), 4, "runs per round")
        _eq(sum(len(r) for r in plan), 12, "total runs")
        return "rounds=3 pairs=2 -> 12 runs, order b,c,b,c"

    def plan_odd_pairs() -> str:
        plan = build_plan(2, 1)
        _eq([s.tag(["base", "cand"]) for s in plan[0]], ["base", "cand"], "one pair")
        _eq(sum(len(r) for r in plan), 4, "total runs")
        return "rounds=2 pairs=1 -> 4 runs"

    cases.run("plan/shape", plan_shape)
    cases.run("plan/odd-pairs", plan_odd_pairs)

    # ---------------- owned-process cpu accounting ---------------------- #
    def owned_cpu_scaling() -> str:
        # 0.5 s of CPU over 1 s on 4 cores == 12.5% of the machine
        _approx(cpu_pct_from_delta(0.5, 1.0, 4), 12.5, 1e-9, "half a core")
        _approx(cpu_pct_from_delta(4.0, 1.0, 4), 100.0, 1e-9, "all four cores")
        _eq(cpu_pct_from_delta(1.0, 0.0, 4), None, "zero span")
        _eq(cpu_pct_from_delta(-1.0, 1.0, 4), 0.0, "clock went backwards")
        return "0.5 cpu-s / 1 s / 4 cpus = 12.5% (guards against the inflated-span bug)"

    cases.run("gate/owned-cpu-scaling", owned_cpu_scaling)

    # ---------------- quiet window state machine ------------------------ #
    class _FakeClock:
        def __init__(self) -> None:
            self.t = 0.0

        def __call__(self) -> float:
            return self.t

        def sleep(self, dt: float) -> None:
            self.t += dt

    def wait_reaches_quiet() -> str:
        clock = _FakeClock()
        # busy for 3 samples, then quiet; window is 2.0s, poll 0.5s
        probe = _FakeProbe(
            [_fake_load(7.0, 30.0)] * 3 + [_fake_load(0.4, 4.0)] * 40
        )
        result = wait_for_quiet(probe, window_s=2.0, poll_s=0.5, gpu_max=2.0,
                                cpu_max=10.0, timeout_s=60.0, clock=clock, sleep=clock.sleep)
        _eq(result.ok, True, "quiet found")
        _eq(result.waited_s >= 2.0, True, "waited at least one window")
        _eq(result.samples >= 7, True, "kept sampling while busy")
        return f"waited {result.waited_s:.1f}s over {result.samples} samples"

    def wait_times_out() -> str:
        clock = _FakeClock()
        probe = _FakeProbe([_fake_load(8.0, 40.0)] * 400)
        result = wait_for_quiet(probe, window_s=2.0, poll_s=0.5, gpu_max=2.0,
                                cpu_max=10.0, timeout_s=10.0, clock=clock, sleep=clock.sleep)
        _eq(result.ok, False, "must give up")
        _eq(result.waited_s >= 10.0, True, "respected the timeout")
        return f"gave up after {result.waited_s:.1f}s ({result.samples} samples)"

    def wait_needs_continuous_window() -> str:
        clock = _FakeClock()
        # quiet 1.5 s, one dirty sample, quiet again: must not fire at 2.0 s
        seq = [_fake_load(0.2, 3.0)] * 4 + [_fake_load(9.0, 3.0)] + [_fake_load(0.2, 3.0)] * 40
        probe = _FakeProbe(seq)
        result = wait_for_quiet(probe, window_s=2.0, poll_s=0.5, gpu_max=2.0,
                                cpu_max=10.0, timeout_s=60.0, clock=clock, sleep=clock.sleep)
        _eq(result.ok, True, "quiet eventually")
        _eq(result.waited_s >= 2.5, True, "dirty sample reset the window")
        return f"window reset after one dirty sample, total {result.waited_s:.1f}s"

    cases.run("gate/waits-for-quiet", wait_reaches_quiet)
    cases.run("gate/gives-up-on-timeout", wait_times_out)
    cases.run("gate/continuous-window-required", wait_needs_continuous_window)

    # ---------------- run judging --------------------------------------- #
    def judge_clean() -> str:
        loads = [_fake_load(0.5, 4.0) for _ in range(8)]
        verdict = judge_run(loads, gpu_max=2.0, cpu_max=10.0, max_bad_frac=0.1,
                            spike_mult=4.0, gpu_checked=True)
        _eq(verdict.valid, True, "clean run is valid")
        return "8 quiet samples -> valid"

    def judge_burst() -> str:
        loads = [_fake_load(0.3, 4.0)] * 7 + [_fake_load(24.0, 6.0)]
        verdict = judge_run(loads, gpu_max=2.0, cpu_max=10.0, max_bad_frac=0.1,
                            spike_mult=4.0, gpu_checked=True)
        _eq(verdict.valid, False, "one 24% spike must invalidate a 1 s run")
        _eq("spike" in verdict.reason, True, f"reason mentions spike: {verdict.reason}")
        return verdict.reason

    def judge_slow_noise() -> str:
        loads = [_fake_load(3.0, 5.0) for _ in range(10)]
        verdict = judge_run(loads, gpu_max=2.0, cpu_max=10.0, max_bad_frac=0.1,
                            spike_mult=4.0, gpu_checked=True)
        _eq(verdict.valid, False, "sustained 3% > 2% must invalidate")
        _approx(verdict.bad_frac, 1.0, 1e-9, "bad fraction")
        return verdict.reason

    def judge_cpu() -> str:
        loads = [_fake_load(0.2, 4.0, foreign_cpu=14.0) for _ in range(6)]
        verdict = judge_run(loads, gpu_max=2.0, cpu_max=10.0, max_bad_frac=0.1,
                            spike_mult=4.0, gpu_checked=True)
        _eq(verdict.valid, False, "foreign CPU over 10% invalidates")
        return verdict.reason

    def judge_no_gpu_backend() -> str:
        loads = [_fake_load(None, 5.0) for _ in range(6)]
        verdict = judge_run(loads, gpu_max=2.0, cpu_max=10.0, max_bad_frac=0.1,
                            spike_mult=4.0, gpu_checked=False)
        _eq(verdict.valid, True, "CPU-only gate still validates")
        _eq(verdict.gpu_checked, False, "flagged as not GPU-checked")
        return "CPU-only fallback still gates"

    cases.run("judge/clean-run", judge_clean)
    cases.run("judge/single-spike-invalidates", judge_burst)
    cases.run("judge/sustained-noise-invalidates", judge_slow_noise)
    cases.run("judge/foreign-cpu-invalidates", judge_cpu)
    cases.run("judge/no-gpu-backend", judge_no_gpu_backend)

    # ---------------- round retry / dropped accounting ------------------- #
    def round_retry_drops_contaminated() -> str:
        cfg = GateConfig(rounds=2, pairs=1, max_attempts=3, max_bad_frac=0.1, window_s=0.0, poll_s=0.01)
        sides = [_fake_side("base"), _fake_side("cand")]
        # round 1 attempt 1: contaminated (2 runs), attempt 2: clean
        # round 2 attempt 1: clean
        script = [
            (False, {"tg128": 100.0}), (False, {"tg128": 100.0}),
            (True, {"tg128": 143.1}), (True, {"tg128": 151.7}),
            (True, {"tg128": 143.0}), (True, {"tg128": 151.6}),
        ]
        gate = Gate(cfg, sides, _FakeProbe([_fake_load(0.4, 4.0)]), runner=_scripted_runner(script))
        gate.run()
        _eq(gate.totals["valid_rounds"], 2, "both rounds valid on retry")
        _eq(gate.totals["attempts"], 6, "6 command runs")
        _eq(gate.totals["dropped_runs"], 2, "the contaminated round attempt is dropped")
        res = gate.results()["tg128"]
        _approx(res["ratio"]["value"], 151.65 / 143.05, 1e-4, "ratio from retried round only")
        _eq(res["dropped_runs"], 2, "reported dropped runs")
        _eq(res["attempts"], 6, "reported attempts")
        per_round = sum(e["dropped_runs"] for e in gate.rounds)
        _eq(per_round, gate.totals["dropped_runs"], "per-round dropped runs add up")
        _eq(sum(len(e["runs"]) for e in gate.rounds), 6, "all attempts kept in the report")
        _eq(any(not r["accepted"] for e in gate.rounds for r in e["runs"]), True,
            "voided runs are visible with accepted=False")
        return "1 voided attempt (2 runs) dropped, ratio from the retry only"

    def round_gives_up_after_max_attempts() -> str:
        cfg = GateConfig(rounds=1, pairs=1, max_attempts=2, max_bad_frac=0.1, window_s=0.0, poll_s=0.01)
        sides = [_fake_side("base"), _fake_side("cand")]
        script = [(False, {"tg128": 100.0})]
        gate = Gate(cfg, sides, _FakeProbe([_fake_load(0.4, 4.0)]), runner=_scripted_runner(script))
        gate.run()
        _eq(gate.totals["invalid_rounds"], 1, "round abandoned")
        _eq(gate.totals["attempts"], 4, "2 attempts x 2 runs")
        _eq(gate.totals["dropped_runs"], 4, "all four runs dropped")
        _eq(gate.results(), {}, "no results")
        return "2 attempts x 2 runs all dropped, no result"

    def contaminated_round_skews_naive_ratio() -> str:
        # Chrome kicked in for the last 3 of 6 rounds and slowed *both* sides,
        # the base more than the candidate.  Paired medians over the quiet rounds
        # stay honest; keeping the dirty rounds drags the ratio to ~1.00.
        clean = [(143.0, 151.6), (143.2, 151.8), (143.1, 151.7)]
        contaminated = [(171.8, 165.0), (172.0, 166.0), (172.2, 166.2)]
        good = aggregate_test(clean)
        naive = aggregate_test(clean + contaminated)
        _approx(good["ratio"]["value"], 1.06, 0.005, "clean ratio")
        _eq(abs(naive["ratio"]["value"] - 1.06) > 0.03, True,
            f"naive ratio {naive['ratio']['value']} should be visibly wrong")
        return (f"valid rounds ratio={good['ratio']['value']:.4f}, "
                f"if contaminated rounds were kept={naive['ratio']['value']:.4f}")

    cases.run("gate/round-retry", round_retry_drops_contaminated)
    cases.run("gate/gives-up-after-max-attempts", round_gives_up_after_max_attempts)
    cases.run("gate/contamination-skews-naive-ratio", contaminated_round_skews_naive_ratio)

    # ---------------- formatting ---------------------------------------- #
    def format_line() -> str:
        agg = aggregate_test([(143.0, 151.6), (144.0, 152.6), (142.5, 151.1)])
        agg["dropped_runs"] = 1
        agg["attempts"] = 7
        line = format_test_line("tg128", agg)
        _eq(line.startswith("tg128: base "), True, "starts with test name")
        for token in (" | cand ", " | ratio ", " | dropped 1/7"):
            _eq(token in line, True, f"missing {token!r} in {line}")
        _eq(re.fullmatch(
            r"tg128: base \d+\.\d\d ± [\d.]+ \| cand \d+\.\d\d ± [\d.]+ \| "
            r"ratio \d\.\d\d\d ± [\d.]+ \| dropped 1/7", line) is not None, True, line)
        return line

    cases.run("format/one-line-summary", format_line)

    total = cases.ok + len(cases.failed)
    print()
    print(f"self-test: {total} cases, {cases.ok} ok, {len(cases.failed)} failed, "
          f"{len(cases.skipped)} skipped")
    for note in cases.dropped_note:
        print(f"  evidence: {note}")
    if cases.failed:
        for name, err in cases.failed:
            print(f"  FAILED {name}: {err}")
        return 1
    print("no GPU work was performed (synthetic loads + saved logs only)")
    return 0


# --------------------------------------------------------------------------- #
# report assembly
# --------------------------------------------------------------------------- #


def build_report(
    cfg: GateConfig,
    sides: Sequence[Side],
    probe: LoadProbe | None,
    gate: Gate | None,
    *,
    started_utc: str,
    dry_run: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tags = [s.tag for s in sides] if sides else ["base", "cand"]
    plan_dump = [
        {"round": i, "slots": [{"side": s.tag(tags), "pair": s.pair} for s in slots]}
        for i, slots in enumerate(build_plan(cfg.rounds, cfg.pairs), 1)
    ]
    monitor: dict[str, Any] = {
        "gpu_backend": "none",
        "cpu_backend": "none",
        "gpu_counter": GPU_COUNTER,
        "cpu_counter": CPU_COUNTER,
        "cpu_count": os.cpu_count(),
        "notes": [],
    }
    if probe is not None:
        monitor["gpu_backend"] = "pdh" if probe.gpu is not None else "none (GPU counters unavailable)"
        monitor["cpu_backend"] = probe.cpu.backend
        monitor["notes"] = list(dict.fromkeys(probe.notes))
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "dry_run": dry_run,
        "wall_s": None,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "config": {
            "rounds": cfg.rounds,
            "pairs": cfg.pairs,
            "gpu_max_pct": cfg.gpu_max,
            "cpu_max_pct": cfg.cpu_max,
            "gpu_max_pct_run": cfg.gpu_run,
            "cpu_max_pct_run": cfg.cpu_run,
            "window_s": cfg.window_s,
            "poll_s": cfg.poll_s,
            "wait_timeout_s": cfg.wait_timeout_s,
            "max_attempts": cfg.max_attempts,
            "max_bad_frac": cfg.max_bad_frac,
            "spike_mult": cfg.spike_mult,
            "run_timeout_s": cfg.run_timeout_s,
            "tests_filter": cfg.tests,
            "seed": cfg.seed,
        },
        "sides": [s.to_json() for s in sides],
        "plan": plan_dump,
        "monitor": monitor,
        "quiet_waits": gate.quiet_waits if gate else [],
        "rounds": gate.rounds if gate else [],
        "results": gate.results() if gate else {},
        "totals": dict(gate.totals) if gate else {},
        "aborted": gate.aborted if gate else None,
        "limitations": [
            "the gate sees load, not its effect: thermal drift between quiet windows is invisible",
            "foreign_gpu_pct sums engine instances of all adapters and engine types, so it can exceed 100%",
            "GPU counters are WDDM-level; some driver work is booked to pid 4 (System)",
            "run-level validity is a threshold test, not a statistical one",
            "a run shorter than poll_s gets only 1-2 load samples",
            "llama-bench fresh process each run: load-order effects are not modelled",
        ],
    }
    if extra:
        report.update(extra)
    return report


def write_report(report: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_env_overrides(text: str | None) -> dict[str, str]:
    if not text:
        return {}
    out: dict[str, str] = {}
    for part in re.split(r"[;\n]", text):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"--env expects K=V;K=V, got {part!r}")
        key, value = part.split("=", 1)
        out[key.strip()] = value.strip()
    return out


SIDE_PLACEHOLDERS = ("{side}", "%SIDE%", "%side%", "@side@")


def expand_side(text: str, tag: str) -> str:
    """Substitute the side tag.

    PowerShell treats {side} as a script block and mangles it, so %SIDE% and
    @side@ exist as shell-safe aliases; on the command line quote it: '{side}'.
    """
    for token in SIDE_PLACEHOLDERS:
        text = text.replace(token, tag)
    return text


def build_sides(args: argparse.Namespace) -> list[Side]:
    template = list(args.command)
    if not template and args.dry_run:
        template = ["<command>"]
    sides: list[Side] = []
    for tag, extra_args, extra_env in (
        (args.base_tag, args.base_args, args.base_env),
        (args.cand_tag, args.cand_args, args.cand_env),
    ):
        argv = [expand_side(part, tag) for part in template]
        if extra_args:
            argv += shlex.split(extra_args)
        env = dict(os.environ)
        for key, value in parse_env_overrides(extra_env).items():
            env[key] = expand_side(value, tag)
        env["QUIET_GATE_SIDE"] = tag
        sides.append(Side(tag=tag, argv=argv, env=env))
    return sides


def _default_report_path() -> Path:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return DEFAULT_REPORT_DIR / f"gate-{stamp}.json"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="quiet_gate.py",
        description="Wait for a quiet machine, run an alternating base/cand series, "
                    "drop contaminated rounds, report the candidate/base ratio.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  py -3.11 bench/quiet_gate.py --rounds 3 --pairs 2 -- "
            "llama-bench -m model.gguf -ngl 99 -fa 0 -p 512 -n 128 -r 1\n"
            "  py -3.11 bench/quiet_gate.py --dry-run --rounds 3 --pairs 2\n"
            "  py -3.11 bench/quiet_gate.py --self-test --verbose\n"
            "  py -3.11 bench/quiet_gate.py --parse-log bench/q4kt/sweep.txt\n"
        ),
    )
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS,
                        help="rounds of the paired series (default 3)")
    parser.add_argument("--pairs", type=int, default=DEFAULT_PAIRS,
                        help="base/cand pairs inside one round (default 2)")
    parser.add_argument("--gpu-max", type=float, default=DEFAULT_GPU_MAX,
                        help="max foreign GPU %% to call the machine quiet (default 2)")
    parser.add_argument("--cpu-max", type=float, default=DEFAULT_CPU_MAX,
                        help="max CPU %% to call the machine quiet (default 10)")
    parser.add_argument("--gpu-max-run", type=float, default=None,
                        help="max foreign GPU %% during a run (default: same as --gpu-max)")
    parser.add_argument("--cpu-max-run", type=float, default=None,
                        help="max CPU %% during a run (default: same as --cpu-max)")
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW,
                        help="seconds of continuous quiet required (default 5)")
    parser.add_argument("--poll", type=float, default=DEFAULT_POLL,
                        help="monitor sampling interval in seconds (default 0.25)")
    parser.add_argument("--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT,
                        help="give up waiting for quiet after this many seconds (default 900)")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS,
                        help="attempts per round before it is abandoned (default 3)")
    parser.add_argument("--max-bad-frac", type=float, default=DEFAULT_MAX_BAD_FRAC,
                        help="fraction of dirty samples that invalidates a run (default 0.10)")
    parser.add_argument("--spike-mult", type=float, default=DEFAULT_SPIKE_MULT,
                        help="a single sample above gpu_max*MULT voids the run (default 4)")
    parser.add_argument("--run-timeout", type=float, default=DEFAULT_RUN_TIMEOUT,
                        help="kill a single command run after this many seconds")
    parser.add_argument("--base-tag", default="base", help="name of the A side (default base)")
    parser.add_argument("--cand-tag", default="cand", help="name of the B side (default cand)")
    parser.add_argument("--base-args", default="", help="extra argv for the A side")
    parser.add_argument("--cand-args", default="", help="extra argv for the B side")
    parser.add_argument("--base-env", default="", help="extra env for the A side: K=V;K2=V2")
    parser.add_argument("--cand-env", default="", help="extra env for the B side: K=V;K2=V2")
    parser.add_argument("--tests", default="", help="comma separated tests to report (default all)")
    parser.add_argument("--seed", type=int, default=20261201, help="bootstrap RNG seed")
    parser.add_argument("--gpu-backend", choices=["auto", "pdh", "none"], default="auto",
                        help="GPU load source (default pdh via \\GPU Engine(*))")
    parser.add_argument("--cpu-backend", choices=["auto", "psutil", "pdh"], default="auto",
                        help="CPU load source (default psutil, else PDH)")
    parser.add_argument("--ignore-pid", type=int, action="append", default=[],
                        help="PID to treat as ours (repeatable)")
    parser.add_argument("--report", default="", help="JSON report path")
    parser.add_argument("--progress", choices=["stderr", "stdout", "off"], default="stderr",
                        help="where round-by-round progress goes (default stderr; "
                             "PowerShell turns redirected stderr into error records, use off)")
    parser.add_argument("--json", action="store_true", help="also dump the full report to stdout")
    parser.add_argument("--dry-run", action="store_true", help="plan + current load only")
    parser.add_argument("--self-test", action="store_true", help="run parser/aggregator/gate tests")
    parser.add_argument("--parse-log", default="", help="parse a saved log and print the records")
    parser.add_argument("--verbose", action="store_true", help="per-case self-test detail")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="command template after --; {side} becomes the side tag")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test(verbose=args.verbose)
    if args.parse_log:
        return print_parse_log(args.parse_log, as_json=args.json)
    if args.rounds < 1 or args.pairs < 1:
        parser.error("--rounds and --pairs must be >= 1")

    command = [c for c in args.command if c != "--"]
    args.command = command
    if not command and not args.dry_run:
        parser.error("no command given; put it after -- (or use --dry-run)")

    sides = build_sides(args)
    # QUIET_GATE_SIDE always differs; it must not count as "different sides"
    def _env_sig(env: dict[str, str]) -> dict[str, str]:
        return {k: v for k, v in env.items() if k != "QUIET_GATE_SIDE"}

    if sides[0].argv == sides[1].argv and _env_sig(sides[0].env) == _env_sig(sides[1].env):
        print("warning: base and cand commands are identical -- the ratio measures noise only\n"
              "         (use --cand-args / --cand-env / --base-env or a '{side}' placeholder)",
              file=sys.stderr)

    if args.progress == "stdout":
        progress: Callable[[str], None] = lambda msg: print(msg, flush=True)
    elif args.progress == "off":
        progress = lambda msg: None
    else:
        progress = lambda msg: print(msg, file=sys.stderr, flush=True)

    cfg = GateConfig(
        rounds=args.rounds,
        pairs=args.pairs,
        gpu_max=args.gpu_max,
        cpu_max=args.cpu_max,
        gpu_max_run=args.gpu_max_run,
        cpu_max_run=args.cpu_max_run,
        window_s=args.window,
        poll_s=args.poll,
        wait_timeout_s=args.wait_timeout,
        max_attempts=args.max_attempts,
        max_bad_frac=args.max_bad_frac,
        spike_mult=args.spike_mult,
        run_timeout_s=args.run_timeout,
        tests=[t.strip().lower() for t in args.tests.split(",") if t.strip()],
        seed=args.seed,
    )

    started = utc_now()
    t0 = time.monotonic()
    exe_names = []
    for side in sides:
        if side.argv:
            exe_names.append(Path(side.argv[0]).name)
    probe = LoadProbe(
        gpu_backend=args.gpu_backend,
        cpu_backend=args.cpu_backend,
        ignore_pids=args.ignore_pid,
        exe_names=exe_names,
    )
    try:
        if args.dry_run:
            dry_run(cfg, sides, probe, lambda msg: print(msg))
            sample = probe.sample()
            report = build_report(
                cfg, sides, probe, None, started_utc=started, dry_run=True,
                extra={"dry_run_sample": sample.lean_json(),
                       "gpu_by_luid": {k: _r(v, 2) for k, v in sample.gpu_by_luid.items()},
                       "gpu_by_pid": {str(k): _r(v, 2) for k, v in
                                      sorted(sample.gpu_by_pid.items(), key=lambda kv: -kv[1])[:10]}},
            )
            report["wall_s"] = _r(time.monotonic() - t0, 2)
            path = write_report(report, Path(args.report) if args.report else _default_report_path())
            print(f"report: {path}", file=sys.stderr)
            if args.json:
                print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0

        gate = Gate(
            cfg,
            sides,
            probe,
            log=progress,
        )
        log = progress
        gpu_backend = "pdh" if probe.gpu is not None else "none"
        log(f"quiet_gate: rounds={cfg.rounds} pairs={cfg.pairs} "
            f"gpu<={cfg.gpu_max}% cpu<={cfg.cpu_max}% window={cfg.window_s}s "
            f"(gpu={gpu_backend}, cpu={probe.cpu.backend}, {os.cpu_count()} cpus)")
        for side in sides:
            log(f"  {side.tag}: {subprocess.list2cmdline(side.argv)}")
        for note in probe.notes:
            log(f"  note: {note}")
        try:
            gate.run()
        except KeyboardInterrupt:
            gate.aborted = "keyboard interrupt"
            log("interrupted, writing partial report")
        report = build_report(
            cfg, sides, probe, gate, started_utc=started, dry_run=False,
        )
        report["wall_s"] = _r(time.monotonic() - t0, 2)
        if probe.gpu is not None:
            try:
                report["monitor"]["gpu_instances_live"] = len(probe.gpu.counter.read())
            except Exception:
                pass

        path = write_report(report, Path(args.report) if args.report else _default_report_path())
        results = report["results"]
        tests = [t for t in results if results[t].get("ratio")]
        totals = report["totals"]
        if gate.aborted:
            # Never got a quiet window: nothing was measured, and the wrapped
            # command was not allowed to run a single time.
            print(f"aborted: {gate.aborted} (no quiet window, nothing was measured)",
                  file=sys.stderr)
            progress(f"report: {path}")
            return 3
        if not results or totals["valid_rounds"] == 0:
            print("no usable measurements (no valid round)", file=sys.stderr)
            progress(f"report: {path}")
            return 5
        for test in tests:
            print(format_test_line(test, results[test]))
        if not tests:
            print("valid rounds produced no test present on both sides", file=sys.stderr)
        progress(f"report: {path}")
        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        if totals["invalid_rounds"] > 0 or totals["dropped_runs"] > 0:
            return 4
        return 0
    finally:
        probe.close()


if __name__ == "__main__":
    sys.exit(main())
