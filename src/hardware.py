"""Hardware detection and statevector memory estimation helpers."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional

BYTES_COMPLEX64 = 8    # fp32 amplitudes (what the `nvidia` target uses by default)
BYTES_COMPLEX128 = 16  # fp64 amplitudes (what the `qpp-cpu` target uses)
GB = 1024**3

# A simulator needs more than the raw statevector (scratch buffers, runtime,
# measurement bookkeeping). Memory-fit checks demand this much headroom.
DEFAULT_HEADROOM = 1.25


def bytes_per_amplitude(precision: str) -> int:
    """Return bytes per complex amplitude for ``"fp32"`` or ``"fp64"``."""
    table = {"fp32": BYTES_COMPLEX64, "fp64": BYTES_COMPLEX128}
    if precision not in table:
        raise ValueError(f"precision must be 'fp32' or 'fp64', got {precision!r}")
    return table[precision]


def estimate_statevector_bytes(n_qubits: int, precision: str = "fp64") -> int:
    """Raw statevector size: ``2**n * bytes_per_amplitude``."""
    if n_qubits < 0:
        raise ValueError("n_qubits must be non-negative")
    return (2**n_qubits) * bytes_per_amplitude(precision)


def estimate_statevector_gb(n_qubits: int, precision: str = "fp64") -> float:
    """Raw statevector size in GiB."""
    return estimate_statevector_bytes(n_qubits, precision) / GB


def fits_in_memory(
    n_qubits: int,
    precision: str,
    available_bytes: Optional[int],
    headroom: float = DEFAULT_HEADROOM,
) -> bool:
    """True if the statevector (times ``headroom``) fits in ``available_bytes``.

    ``available_bytes=None`` means "unknown", which is treated as not fitting.
    """
    if available_bytes is None:
        return False
    return estimate_statevector_bytes(n_qubits, precision) * headroom <= available_bytes


def available_ram_bytes() -> Optional[int]:
    """Memory currently available to this process (cgroup limit aware)."""
    candidates = []
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    candidates.append(int(line.split()[1]) * 1024)
                    break
    except OSError:
        pass
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as fh:
                raw = fh.read().strip()
            if raw.isdigit() and int(raw) < 1 << 60:
                candidates.append(int(raw))
        except OSError:
            continue
    if not candidates:
        try:
            candidates.append(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES"))
        except (ValueError, OSError, AttributeError):
            return None
    return min(candidates)


@dataclass(frozen=True)
class GpuInfo:
    """Description of the first visible NVIDIA GPU."""

    name: str
    total_bytes: int
    free_bytes: int
    driver: str
    count: int


def detect_gpu() -> Optional[GpuInfo]:
    """Query ``nvidia-smi``. Returns ``None`` when no usable NVIDIA GPU exists."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout.strip().splitlines()
    except (subprocess.SubprocessError, OSError):
        return None
    if not out:
        return None
    name, total_mib, free_mib, driver = [s.strip() for s in out[0].split(",")]
    return GpuInfo(name=name, total_bytes=int(float(total_mib)) * 1024**2,
                   free_bytes=int(float(free_mib)) * 1024**2, driver=driver, count=len(out))


def cpu_model() -> str:
    """Best-effort CPU model string."""
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def describe_hardware() -> dict:
    """Machine summary used in logs and the README."""
    gpu = detect_gpu()
    ram = available_ram_bytes()
    return {
        "cpu": cpu_model(),
        "cpu_threads": os.cpu_count(),
        "ram_available_gb": None if ram is None else round(ram / GB, 2),
        "gpu": None if gpu is None else gpu.name,
        "gpu_vram_gb": None if gpu is None else round(gpu.total_bytes / GB, 2),
        "gpu_driver": None if gpu is None else gpu.driver,
        "gpu_count": 0 if gpu is None else gpu.count,
        "python": platform.python_version(),
    }
