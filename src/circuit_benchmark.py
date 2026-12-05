"""Benchmark identical terminal-sampling workloads in fresh processes."""
from __future__ import annotations

import argparse
import csv
import json
from importlib.metadata import version as package_version
import os
from pathlib import Path
import platform
import random
import resource
import statistics
import subprocess
import sys
import time

from src.hardware import available_ram_bytes, describe_hardware, estimate_statevector_bytes, fits_in_memory

PRECISION = {"qpp-cpu": "fp64", "nvidia-fp64": "fp64",
             "qsim": "fp32", "nvidia-fp32": "fp32"}
WORKLOADS = ("ghz", "random", "qaoa", "hea")


def circuit(workload, n, layers, seed):
    """Return a backend-independent gate list with a fixed seeded workload."""
    rng = random.Random(seed)
    if workload == "ghz":
        return [("h", (0,), None)] + [("cx", (i, i + 1), None) for i in range(n - 1)]

    gates = []
    if workload == "qaoa":
        gates.extend(("h", (i,), None) for i in range(n))
    for layer in range(layers):
        if workload == "qaoa":
            gamma, beta = (rng.uniform(-1, 1) for _ in range(2))
            for i in range(n):
                j = (i + 1) % n
                if n == 2 and i == 1:
                    break
                gates.extend([("cx", (i, j), None), ("rz", (j,), 2 * gamma),
                              ("cx", (i, j), None)])
            gates.extend(("rx", (i,), 2 * beta) for i in range(n))
        else:
            for i in range(n):
                axes = (rng.choice(("rx", "ry", "rz")),) if workload == "random" else ("ry", "rz")
                gates.extend((axis, (i,), rng.uniform(-3.14, 3.14)) for axis in axes)
            order = list(range(n))
            if workload == "random":
                rng.shuffle(order)
            for i in range(layer % 2, n - 1, 2):
                gates.append(("cx", (order[i], order[i + 1]), None))
    return gates


def cirq_program(n, gates):
    import cirq

    qubits = cirq.LineQubit.range(n)
    operations = []
    for name, indices, angle in gates:
        gate = {"h": cirq.H, "cx": cirq.CNOT}[name] if angle is None else getattr(cirq, name)(angle)
        operations.append(gate.on(*(qubits[i] for i in indices)))
    return cirq.Circuit(operations), qubits


def cudaq_program(n, gates):
    import cudaq

    program = cudaq.make_kernel()
    qubits = program.qalloc(n)
    for name, indices, angle in gates:
        operands = [qubits[i] for i in indices]
        if angle is not None:
            operands.insert(0, angle)
        getattr(program, name)(*operands)
    return program, qubits


def sampler(config, gates):
    n, shots = config["n"], config["shots"]
    backend = config["backend"]
    if backend == "qsim":
        import cirq
        import qsimcirq

        program, qubits = cirq_program(n, gates)
        program.append(cirq.measure(*qubits))
        simulator = qsimcirq.QSimSimulator(
            qsim_options=qsimcirq.QSimOptions(cpu_threads=config["threads"]),
            seed=config["seed"], circuit_memoization_size=1)
        return lambda: simulator.run(program, repetitions=shots), package_version("qsimcirq")

    import cudaq

    if backend == "qpp-cpu":
        cudaq.set_target(backend)
    else:
        cudaq.set_target("nvidia", option=PRECISION[backend])
    cudaq.set_random_seed(config["seed"])
    program, qubits = cudaq_program(n, gates)
    program.mz(qubits)
    return lambda: cudaq.sample(program, shots_count=shots), cudaq.__version__.splitlines()[0]


def gpu_query(fields):
    return subprocess.check_output(
        ["nvidia-smi", "--id=" + os.environ["CUDA_VISIBLE_DEVICES"],
         "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).strip()


def worker(config):
    affinity = sorted(os.sched_getaffinity(0))
    backend = config["backend"]
    if backend.startswith("nvidia"):
        available = int(gpu_query("memory.free")) * 1024**2
    else:
        os.sched_setaffinity(0, affinity[:config["threads"]])
        available = available_ram_bytes()
    if not fits_in_memory(config["n"], PRECISION[backend], available, config["headroom"]):
        return {"skip": "statevector estimate exceeds memory budget"}
    gates = circuit(config["workload"], config["n"], config["layers"], config["seed"])
    sample, version = sampler(config, gates)
    for _ in range(config["warmup"]):
        sample()

    monitor = None
    samples = []
    if config["backend"].startswith("nvidia"):
        import threading

        stop = threading.Event()

        def poll():
            while not stop.is_set():
                try:
                    used, util = gpu_query("memory.used,utilization.gpu").split(",")
                    samples.append((int(used), int(util)))
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
                stop.wait(0.1)

        monitor = threading.Thread(target=poll)
        monitor.start()
    try:
        times = []
        for _ in range(config["repeats"]):
            start = time.perf_counter()
            sample()
            times.append(time.perf_counter() - start)
    finally:
        if monitor is not None:
            stop.set()
            monitor.join()
    return {
        **config, "precision": PRECISION[backend], "backend_version": version,
        "statevector_bytes": estimate_statevector_bytes(config["n"], PRECISION[backend]),
        "gates": len(gates), "median_s": statistics.median(times), "times_s": times,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "gpu_samples": len(samples),
        "gpu_peak_device_mib": max((used for used, _ in samples), default=None),
        "gpu_mean_device_util_pct": statistics.mean(util for _, util in samples) if samples else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qubits", nargs="+", type=int, default=[10, 14, 18])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, len(os.sched_getaffinity(0))])
    parser.add_argument("--backends", nargs="+", choices=PRECISION, default=list(PRECISION))
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=WORKLOADS)
    for name, default in (("layers", 3), ("warmup", 1), ("repeats", 5), ("shots", 1),
                          ("seed", 42), ("timeout", 120)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--gpu", default="0", help="nvidia-smi index or GPU UUID")
    parser.add_argument("--headroom", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=Path("results/controlled.json"))
    args = parser.parse_args()
    if (min(args.qubits) < 2 or min(args.threads) < 1
            or max(args.threads) > len(os.sched_getaffinity(0))
            or min(args.layers, args.warmup, args.repeats, args.shots, args.timeout) < 1
            or not 0 <= args.seed < 2**32 or not 1 <= args.headroom < float("inf")):
        parser.error("invalid circuit, thread, sampling, memory or timeout settings")
    rows, skipped, errors = [], [], []
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": args.gpu}
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--id=" + args.gpu, "--query-gpu=name,uuid,driver_version",
             "--format=csv,noheader"], timeout=10, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        gpu = None
    if gpu:
        env["CUDA_VISIBLE_DEVICES"] = gpu.split(",")[1].strip()
    for backend in dict.fromkeys(args.backends):
        if backend.startswith("nvidia") and gpu is None:
            skipped.append({"backend": backend, "reason": "selected NVIDIA device unavailable"})
            continue
        for threads in sorted(set(args.threads)) if not backend.startswith("nvidia") else [1]:
            for workload in dict.fromkeys(args.workloads):
                for n in sorted(set(args.qubits)):
                    config = dict(backend=backend, workload=workload, n=n, threads=threads,
                                  layers=args.layers, seed=args.seed, shots=args.shots,
                                  warmup=args.warmup, repeats=args.repeats, headroom=args.headroom)
                    print(f"{backend} | {workload} | n={n} | host threads={threads}", flush=True)
                    try:
                        output = subprocess.check_output(
                            [sys.executable, "-m", "src.circuit_benchmark", "--worker", json.dumps(config)],
                            env={**env, "MPLBACKEND": "Agg", "OMP_NUM_THREADS": str(threads),
                                 "OPENBLAS_NUM_THREADS": str(threads),
                                 "OMP_DYNAMIC": "FALSE"},
                            text=True, stderr=subprocess.STDOUT, timeout=args.timeout)
                        measurement = json.loads(output.splitlines()[-1])
                        if "skip" in measurement:
                            skipped.append({**config, "reason": measurement["skip"]})
                        else:
                            rows.append(measurement)
                    except (subprocess.SubprocessError, ValueError) as exc:
                        errors.append({**config, "reason": str(exc),
                                       "output": str(getattr(exc, "output", ""))[-2000:]})
    ratios = []
    key = lambda row: (row["precision"], row["workload"], row["n"])
    gpu_rows = {key(row): row for row in rows if row["backend"].startswith("nvidia")}
    for row in rows:
        match = gpu_rows.get(key(row))
        if match and not row["backend"].startswith("nvidia") and match["median_s"] > 0:
            ratios.append(dict(precision=row["precision"], workload=row["workload"], n=row["n"],
                               cpu=row["backend"], cpu_threads=row["threads"], gpu=match["backend"],
                               cpu_over_gpu=row["median_s"] / match["median_s"]))
    cpu_limit = Path("/sys/fs/cgroup/cpu.max")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "hardware": {**describe_hardware(), "selected_gpu": gpu, "platform": platform.platform(),
                     "affinity": sorted(os.sched_getaffinity(0)),
                     "cpu_max": cpu_limit.read_text().strip() if cpu_limit.exists() else None},
        "rows": rows, "ratios": ratios, "skipped": skipped, "errors": errors,
    }, indent=2) + "\n")
    csv_output = args.output.with_suffix(".csv")
    if rows and csv_output != args.output:
        with csv_output.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[field for field in rows[0] if field != "times_s"],
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(rows)} measurements, {len(ratios)} matched ratios, "
          f"{len(skipped)} skips, {len(errors)} errors")
    return 0 if rows and not errors else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(worker(json.loads(sys.argv[2]))))
    else:
        raise SystemExit(main())
