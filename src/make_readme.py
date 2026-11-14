"""Generate README.md from the CSV/JSON files in ``results/``.

Every number in the README is read from files produced by the experiments, so
re-running the pipeline on new hardware (e.g. a GPU machine or Colab) refreshes
the README automatically. Nothing is hard-coded.

Usage::

    python src/make_readme.py [--results-dir results] [--output README.md]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):  # allow `python src/make_readme.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ghz_benchmark import BenchRow, read_csv, speedup_table  # noqa: E402
from src.h2_vqe import CHEMICAL_ACCURACY_MHA, PESPoint, read_pes_csv  # noqa: E402


def _fmt_time(seconds: float) -> str:
    return f"{seconds * 1e3:.1f} ms" if seconds < 1 else f"{seconds:.1f} s"


def ghz_headlines(rows: list[BenchRow]) -> dict:
    """Headline numbers from the GHZ benchmark rows."""
    cpu = [r for r in rows if r.target == "qpp-cpu"]
    gpu = [r for r in rows if r.target == "nvidia"]
    table = speedup_table(rows)
    out = {
        "max_n_any": max(r.n for r in rows),
        "max_n_cpu": max((r.n for r in cpu), default=None),
        "max_n_gpu": max((r.n for r in gpu), default=None),
        "has_gpu": bool(gpu),
        "speedup_n": None, "speedup": None, "peak_speedup": None, "peak_speedup_n": None,
    }
    if table:
        n_last, s_last = table[-1]
        n_peak, s_peak = max(table, key=lambda t: t[1])
        out.update(speedup_n=n_last, speedup=s_last, peak_speedup=s_peak, peak_speedup_n=n_peak)
    return out


def vqe_headlines(points: list[PESPoint], summary: dict) -> dict:
    """Headline numbers from the VQE sweep."""
    # full-precision value from the run summary (the CSV energies are rounded to 1e-10 Ha)
    max_err = float(summary.get("max_abs_error_mHa", max(p.abs_error_mHa for p in points)))
    return {
        "n_points": len(points), "r_min": points[0].R, "r_max": points[-1].R,
        "max_err_mHa": max_err, "all_chem_acc": max_err < CHEMICAL_ACCURACY_MHA,
        "r_eq": summary["equilibrium_R_interpolated"], "e_min": summary["equilibrium_E_interpolated"],
        "grid_r": summary["grid_min_R"], "grid_e": summary["grid_min_E"],
        "conv_err": summary["convergence_error_mHa"], "conv_evals": summary["convergence_evals"],
        "conv_e": summary["convergence_E_vqe"], "conv_fci": summary["convergence_E_fci"],
        "n_terms": summary["n_pauli_terms"],
    }


def resume_bullet(g: dict, v: dict) -> str:
    """Résumé bullet using only measured values (honest wording if no GPU run exists)."""
    vqe_part = (f"VQE with a UCCSD ansatz reproduces the H₂ potential energy curve ({v['n_points']} bond lengths) "
                f"within {v['max_err_mHa']:.1e} mHa of exact FCI "
                f"({'inside' if v['all_chem_acc'] else 'NOT inside'} the 1.6 mHa chemical-accuracy threshold).")
    if g["has_gpu"] and g["speedup"] is not None:
        return (f"GPU-accelerated statevector simulation up to {g['max_n_gpu']} qubits with NVIDIA CUDA-Q/cuStateVec "
                f"({g['speedup']:.1f}× speedup over CPU at n={g['speedup_n']}); {vqe_part}")
    return (f"Built a CUDA-Q GHZ statevector benchmark (CPU baseline measured up to {g['max_n_cpu']} qubits; "
            f"GPU path implemented but not yet measured: no GPU speedup claimed); {vqe_part}")


def render(results_dir: Path) -> str:
    """Return the README text for the experiment outputs in ``results_dir``."""
    rows = read_csv(results_dir / "ghz_benchmark.csv")
    points = read_pes_csv(results_dir / "h2_pes.csv")
    summary = json.loads((results_dir / "vqe_summary.json").read_text())
    hw_path = results_dir / "hardware.json"
    hw: dict = json.loads(hw_path.read_text()) if hw_path.exists() else {}
    g, v = ghz_headlines(rows), vqe_headlines(points, summary)
    rel = results_dir.as_posix()
    has_speedup_plot = (results_dir / "ghz_speedup.png").exists()

    if g["has_gpu"] and g["speedup"] is not None:
        gpu_sentence = (f"On the GPU, the GHZ benchmark reaches {g['max_n_gpu']} qubits and is "
                        f"{g['speedup']:.1f}× faster than the CPU at n={g['speedup_n']} "
                        f"(peak {g['peak_speedup']:.1f}× at n={g['peak_speedup_n']}).")
        speed_row = f"| GPU speedup at largest common n (n={g['speedup_n']}) | {g['speedup']:.1f}× |"
    else:
        gpu_sentence = ("**The GPU benchmark has not been measured yet**: the results in this repo were produced on a "
                        "machine without an NVIDIA GPU. Run `make ghz` on a GPU machine or open "
                        "`notebooks/colab_quickstart.ipynb` on a free Colab T4, then `make report`, and the numbers and "
                        "plots below update automatically.")
        speed_row = "| GPU speedup | not measured (no GPU in this run) |"

    summary_par = (
        f"This repository benchmarks statevector simulation of GHZ circuits with NVIDIA CUDA-Q on CPU (`qpp-cpu`) and GPU "
        f"(`nvidia`), and runs VQE with a UCCSD ansatz on H₂/STO-3G to trace its potential energy curve against exact FCI. "
        f"The largest simulation in the committed results is {g['max_n_any']} qubits. {gpu_sentence} Across "
        f"{v['n_points']} bond lengths ({v['r_min']:.2f}–{v['r_max']:.2f} Å) the maximum VQE error against FCI is "
        f"{v['max_err_mHa']:.2e} mHa, "
        f"{'well within' if v['all_chem_acc'] else 'NOT within'} chemical accuracy (1.6 mHa)."
    )

    hw_lines = []
    if hw:
        hw_lines.append(f"- CPU: {hw.get('cpu')} ({hw.get('cpu_threads')} threads), "
                        f"{hw.get('ram_available_gb')} GB RAM available at run time")
        hw_lines.append(f"- GPU: {hw['gpu']} ({hw.get('gpu_vram_gb')} GB VRAM, driver {hw.get('gpu_driver')})"
                        if hw.get("gpu") else "- GPU: none detected in this run")
        hw_lines.append(f"- Python {hw.get('python')}, {hw.get('cudaq_version')}")
    else:
        hw_lines.append("- (hardware.json not found: re-run `make ghz`)")

    cpu_note = ""
    if g["max_n_cpu"] is not None:
        cpu_note = (f"CPU sweep reached n={g['max_n_cpu']}; larger sizes were skipped by the memory estimator or "
                    f"`--max-qubits`/`--max-point-seconds`, not because they fail.")

    speed_block = (f"![GPU speedup]({rel}/ghz_speedup.png)\n" if has_speedup_plot
                   else "_Speedup plot appears once both CPU and GPU data exist._\n")

    return f"""# gpu-quantum-sim

{summary_par}

| Headline | Value |
|---|---|
| Max qubits simulated (GHZ, any target) | {g['max_n_any']} |
{speed_row}
| Max VQE error vs FCI over the sweep | {v['max_err_mHa']:.2e} mHa |
| VQE equilibrium (spline over the {v['n_points']}-point grid) | R ≈ {v['r_eq']:.3f} Å, E ≈ {v['e_min']:.6f} Ha |
| VQE energy at R = 0.735 Å | {v['conv_e']:.8f} Ha (FCI {v['conv_fci']:.8f} Ha) |

## Results

### GHZ simulation: CPU vs GPU
![GHZ runtime]({rel}/ghz_benchmark.png)
{speed_block}
Median of 5 timed runs after 1 warm-up; error bars are one standard deviation. The CPU target (`qpp-cpu`) runs in
double precision (complex128) and the GPU target (`nvidia`) in single precision (complex64), so the comparison is
"each target's default fast path", not identical numerics. {cpu_note}
Raw data: [`{rel}/ghz_benchmark.csv`]({rel}/ghz_benchmark.csv).

### H₂ VQE (UCCSD, STO-3G, Jordan-Wigner, 4 qubits, {v['n_terms']} Pauli terms)
![VQE convergence]({rel}/vqe_convergence.png)
![H2 potential energy curve]({rel}/h2_pes.png)
![VQE error vs FCI]({rel}/h2_error.png)

At R = 0.735 Å the optimiser converges in {v['conv_evals']} energy evaluations. The grid minimum is at
R = {v['grid_r']:.2f} Å (E = {v['grid_e']:.6f} Ha); the spline-interpolated minimum is the equilibrium value quoted
above (the 0.05 Å grid does not contain 0.735 Å exactly). Raw data: [`{rel}/h2_pes.csv`]({rel}/h2_pes.csv).

## Why this is hard
An n-qubit state needs 2ⁿ complex amplitudes, so memory doubles with every added qubit: 30 qubits is 8 GiB in
complex64 and 16 GiB in complex128, and 40 qubits would already need terabytes. Every gate also touches every
amplitude, so runtime grows exponentially too. GPUs help because the update of each amplitude pair is independent and
the workload is bound by memory bandwidth, which is where GPUs are strong. The benchmark estimates `2ⁿ × bytes` before
each run (with 25% headroom) and skips sizes that do not fit rather than crashing.

## How VQE works
1. **Molecule**: H₂ at bond length R in the STO-3G basis, solved with PySCF to get one- and two-electron integrals.
2. **Hamiltonian**: OpenFermion builds the second-quantised Hamiltonian and the Jordan-Wigner transform maps it to a
   4-qubit sum of {v['n_terms']} Pauli strings, converted to a `cudaq.SpinOperator`.
3. **Circuit**: start from the Hartree-Fock state (two electrons) and apply the UCCSD ansatz (`cudaq.kernels.uccsd`,
   3 parameters for 2 electrons in 4 spin-orbitals).
4. **Classical loop**: SciPy's COBYLA proposes parameters, `cudaq.observe` returns ⟨ψ(θ)|H|ψ(θ)⟩, and the loop repeats
   until convergence. In the sweep each bond length is warm-started from the previous optimum.

## Hardware used
{chr(10).join(hw_lines)}

## Reproduce
```bash
pip install -r requirements.txt     # on CUDA 12 machines: pip install cuda-quantum-cu12==0.16.0.post1 first
make test                           # pytest suite
make quick                          # reduced run, < 2 minutes on CPU, writes results/quick/
make all                            # install, tests, both experiments, plots, this README
```
Scripts: `python src/ghz_benchmark.py --help`, `python src/h2_vqe.py --help`. On a GPU machine the `nvidia` target is
detected automatically; without one it is skipped with a message and every other artifact is still produced. For a
free GPU, use `notebooks/colab_quickstart.ipynb` (Colab T4).

## Limitations
- This is **classical simulation** of quantum circuits; it says nothing about quantum hardware advantage.
- H₂ in STO-3G has only 4 qubits and can be solved exactly (FCI), and UCCSD is exact for it, so the near-zero VQE
  error reflects optimiser tolerance on an ideal simulator with exact expectation values (no shot noise, no hardware
  noise). It validates the pipeline; it is not evidence of scalability to larger molecules.
- CUDA-Q 0.16 ships no chemistry helper, so the Hamiltonian comes from PySCF + OpenFermion.
- Benchmark timings depend on hardware, drivers, thread counts and CUDA-Q version; compare ratios within one machine,
  not absolute numbers across machines. Timings include per-call kernel overhead, which dominates at small n.

## Résumé bullet
> {resume_bullet(g, v)}
"""


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line interface."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--output", type=Path, default=Path("README.md"))
    return p


def main(argv: Optional[list[str]] = None) -> int:
    """Write the README. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    args.output.write_text(render(args.results_dir))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
