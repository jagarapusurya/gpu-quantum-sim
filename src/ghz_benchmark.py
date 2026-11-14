"""GHZ statevector benchmark: CPU (``qpp-cpu``) vs GPU (``nvidia``) with CUDA-Q.

Usage::

    python src/ghz_benchmark.py                 # n = 20..30
    python src/ghz_benchmark.py --quick         # small, CPU-friendly sanity run
    python src/ghz_benchmark.py --max-qubits 32 --output-dir results
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

import cudaq

if __package__ in (None, ""):  # allow `python src/ghz_benchmark.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.hardware import (  # noqa: E402
    DEFAULT_HEADROOM,
    GB,
    available_ram_bytes,
    describe_hardware,
    detect_gpu,
    estimate_statevector_gb,
    fits_in_memory,
)

CSV_FIELDS = ["target", "n", "median_s", "std_s", "est_mem_gb"]

# target name -> simulator precision used for the memory estimate
TARGET_PRECISION = {"qpp-cpu": "fp64", "nvidia": "fp32"}


@cudaq.kernel
def ghz(n: int):
    """Prepare an n-qubit GHZ state and measure every qubit."""
    q = cudaq.qvector(n)
    h(q[0])
    for i in range(n - 1):
        x.ctrl(q[i], q[i + 1])
    mz(q)


@dataclass
class BenchRow:
    """One benchmark data point."""

    target: str
    n: int
    median_s: float
    std_s: float
    est_mem_gb: float


# --------------------------------------------------------------------------- #
# Correctness
# --------------------------------------------------------------------------- #
def check_ghz_correctness(n: int = 8, shots: int = 2000, tol: float = 0.1) -> dict:
    """Sample a GHZ state and assert only |0..0> and |1..1> appear (~50% each).

    Returns the measured counts. Raises ``AssertionError`` on failure.
    """
    counts = cudaq.sample(ghz, n, shots_count=shots)
    allowed = {"0" * n, "1" * n}
    observed = {bits: counts.count(bits) for bits in counts}
    unexpected = set(observed) - allowed
    assert not unexpected, f"unexpected bitstrings in GHZ sample: {sorted(unexpected)[:5]}"
    total = sum(observed.values())
    assert total == shots, f"expected {shots} shots, got {total}"
    for bits in allowed:
        frac = observed.get(bits, 0) / shots
        assert abs(frac - 0.5) <= tol, f"P({bits}) = {frac:.3f}, expected 0.5 +/- {tol}"
    return observed


# --------------------------------------------------------------------------- #
# Target handling
# --------------------------------------------------------------------------- #
def gpu_available() -> bool:
    """True if an NVIDIA GPU is visible to both the driver and CUDA-Q."""
    try:
        return detect_gpu() is not None and cudaq.num_available_gpus() > 0
    except Exception:  # pragma: no cover - defensive: broken CUDA install
        return False


def activate_target(name: str) -> None:
    """Select a CUDA-Q simulator target (fp32 for ``nvidia``)."""
    if name == "nvidia":
        cudaq.set_target("nvidia", option="fp32")
    else:
        cudaq.set_target(name)


def memory_budget_bytes(target: str) -> Optional[int]:
    """Bytes available for the statevector on this target (RAM for CPU, VRAM for GPU)."""
    if target == "nvidia":
        gpu = detect_gpu()
        return None if gpu is None else gpu.free_bytes
    return available_ram_bytes()


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #
def time_once(n: int, shots: int = 1) -> float:
    """Wall-clock seconds for one ``cudaq.sample`` of the n-qubit GHZ kernel."""
    start = time.perf_counter()
    cudaq.sample(ghz, n, shots_count=shots)
    return time.perf_counter() - start


def summarize(times: Iterable[float]) -> tuple[float, float]:
    """Return ``(median, sample standard deviation)``; std is 0 for a single value."""
    values = list(times)
    med = statistics.median(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return med, std


def benchmark_target(
    target: str,
    qubit_range: range,
    warmup: int = 1,
    repeats: int = 5,
    shots: int = 1,
    headroom: float = DEFAULT_HEADROOM,
    max_point_seconds: Optional[float] = None,
    log: Callable[[str], None] = print,
) -> list[BenchRow]:
    """Benchmark one target over ``qubit_range``; skip sizes that don't fit in memory."""
    precision = TARGET_PRECISION[target]
    budget = memory_budget_bytes(target)
    activate_target(target)
    rows: list[BenchRow] = []
    for n in qubit_range:
        est_gb = estimate_statevector_gb(n, precision)
        if not fits_in_memory(n, precision, budget, headroom):
            avail = "unknown" if budget is None else f"{budget / GB:.1f} GB"
            log(f"  [{target}] n={n}: SKIP (needs ~{est_gb * headroom:.1f} GB incl. "
                f"{headroom:.2f}x headroom, available {avail})")
            continue
        warm_times = [time_once(n, shots) for _ in range(warmup)]
        if max_point_seconds and warm_times and max(warm_times) * repeats > max_point_seconds:
            log(f"  [{target}] n={n}: STOP (warm-up {max(warm_times):.1f}s x {repeats} runs "
                f"exceeds --max-point-seconds={max_point_seconds:g})")
            break
        times = [time_once(n, shots) for _ in range(repeats)]
        med, std = summarize(times)
        rows.append(BenchRow(target, n, med, std, est_gb))
        log(f"  [{target}] n={n:>2}: median {med * 1e3:10.2f} ms  std {std * 1e3:8.2f} ms  "
            f"state {est_gb:6.3f} GB")
    return rows


def write_csv(rows: Iterable[BenchRow], path: Path) -> None:
    """Write benchmark rows to CSV with the documented column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            d = asdict(row)
            writer.writerow({"target": d["target"], "n": d["n"],
                             "median_s": f"{d['median_s']:.6f}", "std_s": f"{d['std_s']:.6f}",
                             "est_mem_gb": f"{d['est_mem_gb']:.6f}"})


def read_csv(path: Path) -> list[BenchRow]:
    """Load rows previously written by :func:`write_csv`."""
    with path.open() as fh:
        return [BenchRow(r["target"], int(r["n"]), float(r["median_s"]),
                         float(r["std_s"]), float(r["est_mem_gb"])) for r in csv.DictReader(fh)]


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def speedup_table(rows: list[BenchRow]) -> list[tuple[int, float]]:
    """``(n, cpu_median / gpu_median)`` for every n measured on both targets."""
    cpu = {r.n: r.median_s for r in rows if r.target == "qpp-cpu"}
    gpu = {r.n: r.median_s for r in rows if r.target == "nvidia"}
    return [(n, cpu[n] / gpu[n]) for n in sorted(cpu.keys() & gpu.keys()) if gpu[n] > 0]


def plot_runtime(rows: list[BenchRow], path: Path, subtitle: str = "") -> None:
    """Runtime vs qubit count on a log axis, one line per target."""
    from src.plotting import COLORS, plt, set_style

    set_style()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    styles = {"qpp-cpu": ("CPU (qpp-cpu, fp64)", COLORS["cpu"], "o"),
              "nvidia": ("GPU (nvidia, fp32)", COLORS["gpu"], "s")}
    for target, (label, color, marker) in styles.items():
        pts = sorted((r.n, r.median_s, r.std_s) for r in rows if r.target == target)
        if not pts:
            continue
        ns, med, std = zip(*pts)
        ax.errorbar(ns, med, yerr=std, label=label, color=color, marker=marker,
                    capsize=3, elinewidth=1)
    ax.set_yscale("log")
    ax.set_xlabel("Number of qubits")
    ax.set_ylabel("Median runtime per run (s)")
    ax.set_title("GHZ statevector simulation: runtime vs qubits")
    if subtitle:
        ax.text(0.01, 0.98, subtitle, transform=ax.transAxes, va="top", fontsize=8, alpha=0.7)
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_speedup(rows: list[BenchRow], path: Path) -> bool:
    """Plot CPU/GPU speedup. Returns False (and writes nothing) if no overlap exists."""
    from src.plotting import COLORS, plt, set_style

    table = speedup_table(rows)
    if not table:
        return False
    set_style()
    ns, sp = zip(*table)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(ns, sp, marker="o", color=COLORS["gpu"])
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Number of qubits")
    ax.set_ylabel("Speedup (CPU median / GPU median)")
    ax.set_title("GPU speedup over CPU for GHZ simulation")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line interface."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-qubits", type=int, default=20)
    p.add_argument("--max-qubits", type=int, default=30)
    p.add_argument("--warmup", type=int, default=1, help="untimed warm-up runs per point")
    p.add_argument("--repeats", type=int, default=5, help="timed runs per point")
    p.add_argument("--shots", type=int, default=1, help="shots per sample() call while timing")
    p.add_argument("--targets", nargs="+", default=["qpp-cpu", "nvidia"], choices=list(TARGET_PRECISION))
    p.add_argument("--headroom", type=float, default=DEFAULT_HEADROOM,
                   help="memory safety factor applied to the raw statevector size")
    p.add_argument("--max-point-seconds", type=float, default=None,
                   help="stop a target's sweep once warm-up x repeats would exceed this")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="where to write CSV/plots (default: results/, or results/quick with --quick)")
    p.add_argument("--quick", action="store_true",
                   help="reduced sweep (n=10..18, 3 repeats) that finishes in well under 2 min on CPU")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    """Run the benchmark. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    if args.quick:
        args.min_qubits, args.max_qubits, args.repeats = 10, 18, 3
    out_dir: Path = args.output_dir or Path("results/quick" if args.quick else "results")

    hw = describe_hardware()
    print("Hardware:", hw)
    print(f"CUDA-Q: {cudaq.__version__.splitlines()[0]}")

    print("Correctness check (n=8, 2000 shots)...")
    counts = check_ghz_correctness(8, 2000)
    print(f"  OK: {counts}")

    qubit_range = range(args.min_qubits, args.max_qubits + 1)
    rows: list[BenchRow] = []
    for target in args.targets:
        if target == "nvidia" and not gpu_available():
            print("  [nvidia] SKIPPED: no NVIDIA GPU detected (CPU results only).")
            continue
        print(f"Benchmarking target {target} (n={qubit_range.start}..{qubit_range.stop - 1})")
        try:
            rows += benchmark_target(target, qubit_range, args.warmup, args.repeats, args.shots,
                                     args.headroom, args.max_point_seconds)
        except RuntimeError as exc:  # e.g. cuStateVec library missing
            print(f"  [{target}] SKIPPED: could not run target ({str(exc)[:160]})")
    cudaq.reset_target() if hasattr(cudaq, "reset_target") else None

    if not rows:
        print("No benchmark rows were produced.")
        return 1
    write_csv(rows, out_dir / "ghz_benchmark.csv")
    (out_dir / "hardware.json").write_text(json.dumps(
        {**hw, "cudaq_version": cudaq.__version__.splitlines()[0],
         "gpu_run": any(r.target == "nvidia" for r in rows)}, indent=2))
    subtitle = f"CPU: {hw['cpu']} ({hw['cpu_threads']} threads)" + (f" | GPU: {hw['gpu']}" if hw["gpu"] else "")
    plot_runtime(rows, out_dir / "ghz_benchmark.png", subtitle)
    if plot_speedup(rows, out_dir / "ghz_speedup.png"):
        print(f"Wrote {out_dir / 'ghz_speedup.png'}")
    else:
        print("Speedup plot skipped: needs measurements on both CPU and GPU targets.")
    print(f"Wrote {out_dir / 'ghz_benchmark.csv'} and {out_dir / 'ghz_benchmark.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
