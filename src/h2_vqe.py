"""H2 (STO-3G) VQE with a UCCSD ansatz on CUDA-Q, validated against exact FCI.

Pipeline: geometry -> PySCF/OpenFermion molecular Hamiltonian -> Jordan-Wigner
(4 qubits) -> ``cudaq.SpinOperator`` -> UCCSD kernel from the Hartree-Fock state
-> SciPy COBYLA loop calling ``cudaq.observe``.

Usage::

    python src/h2_vqe.py            # full sweep R = 0.30..2.50 A, step 0.05
    python src/h2_vqe.py --quick    # reduced sweep, well under 2 minutes on CPU
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import cudaq
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

if __package__ in (None, ""):  # allow `python src/h2_vqe.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.hardware import describe_hardware  # noqa: E402

CHEMICAL_ACCURACY_MHA = 1.6
N_QUBITS = 4
N_ELECTRONS = 2
BASIS = "sto-3g"
EQUILIBRIUM_R = 0.735
CSV_FIELDS = ["R", "E_vqe", "E_fci", "E_hf", "abs_error_mHa"]


# --------------------------------------------------------------------------- #
# Hamiltonian
# --------------------------------------------------------------------------- #
def qubit_operator_to_spin_operator(qop, n_qubits: int) -> cudaq.SpinOperator:
    """Convert an OpenFermion ``QubitOperator`` to a ``cudaq.SpinOperator``.

    Every term is built from a full-width Pauli word so that identity terms and
    the total qubit count are preserved. Coefficients must be (numerically) real.
    """
    total = None
    for term, coeff in qop.terms.items():
        if abs(coeff.imag) > 1e-10:
            raise ValueError(f"non-real coefficient {coeff} for term {term}")
        word = ["I"] * n_qubits
        for index, pauli in term:
            word[index] = pauli
        piece = float(coeff.real) * cudaq.SpinOperator.from_word("".join(word))
        total = piece if total is None else total + piece
    if total is None:
        raise ValueError("empty QubitOperator")
    return total


def build_h2_hamiltonian(r_angstrom: float) -> tuple[cudaq.SpinOperator, int]:
    """Jordan-Wigner H2/STO-3G Hamiltonian (incl. nuclear repulsion) at bond length R.

    Returns ``(hamiltonian, n_pauli_terms)``. CUDA-Q 0.16 ships no chemistry
    helper, so this uses PySCF via OpenFermion-PySCF, as recommended by the spec.
    """
    from openfermion import MolecularData, get_fermion_operator, jordan_wigner
    from openfermionpyscf import run_pyscf

    geometry = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, float(r_angstrom)))]
    with tempfile.TemporaryDirectory() as tmp:
        mol = MolecularData(geometry, BASIS, multiplicity=1, charge=0, data_directory=tmp)
        mol = run_pyscf(mol, run_scf=True, run_fci=False)
        qop = jordan_wigner(get_fermion_operator(mol.get_molecular_hamiltonian()))
    return qubit_operator_to_spin_operator(qop, N_QUBITS), len(qop.terms)


# --------------------------------------------------------------------------- #
# Exact reference energies (PySCF)
# --------------------------------------------------------------------------- #
def exact_energies(r_angstrom: float) -> tuple[float, float]:
    """Return ``(E_HF, E_FCI)`` in Hartree for H2/STO-3G at bond length R."""
    from pyscf import fci, gto, scf

    mol = gto.M(atom=f"H 0 0 0; H 0 0 {r_angstrom}", basis=BASIS, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run()
    e_fci = fci.FCI(mf).kernel()[0]
    return float(mf.e_tot), float(e_fci)


def hydrogen_atom_energy() -> float:
    """Ground-state energy of one H atom in STO-3G (UHF, doublet), in Hartree."""
    from pyscf import gto, scf

    mol = gto.M(atom="H 0 0 0", basis=BASIS, spin=1, verbose=0)
    return float(scf.UHF(mol).run().e_tot)


# --------------------------------------------------------------------------- #
# Ansatz and optimisation
# --------------------------------------------------------------------------- #
@cudaq.kernel
def uccsd_ansatz(thetas: list[float]):
    """Hartree-Fock reference (qubits 0,1 occupied) followed by UCCSD."""
    q = cudaq.qvector(4)
    x(q[0])
    x(q[1])
    cudaq.kernels.uccsd(q, thetas, 2, 4)


def n_uccsd_parameters() -> int:
    """Number of UCCSD amplitudes for 2 electrons in 4 spin-orbitals (3)."""
    return int(cudaq.kernels.uccsd_num_parameters(N_ELECTRONS, N_QUBITS))


def energy(hamiltonian: cudaq.SpinOperator, params: Sequence[float]) -> float:
    """<psi(params)| H |psi(params)> via ``cudaq.observe``."""
    return float(cudaq.observe(uccsd_ansatz, hamiltonian, [float(p) for p in params]).expectation())


@dataclass
class VQEResult:
    """Outcome of one VQE optimisation."""

    energy: float
    params: np.ndarray
    history: list[float] = field(default_factory=list)  # energy at every function evaluation
    n_evals: int = 0


def run_vqe(
    hamiltonian: cudaq.SpinOperator,
    x0: Optional[Sequence[float]] = None,
    method: str = "COBYLA",
    maxiter: int = 500,
    tol: float = 1e-9,
    rhobeg: float = 0.1,
) -> VQEResult:
    """Minimise the UCCSD energy with SciPy, recording the energy of every evaluation."""
    n_params = n_uccsd_parameters()
    start = np.zeros(n_params) if x0 is None else np.asarray(x0, dtype=float)
    history: list[float] = []

    def objective(p: np.ndarray) -> float:
        e = energy(hamiltonian, p)
        history.append(e)
        return e

    options = {"maxiter": maxiter} if method != "COBYLA" else {"maxiter": maxiter, "rhobeg": rhobeg}
    res = minimize(objective, start, method=method, tol=tol, options=options)
    best = int(np.argmin(history))
    return VQEResult(energy=float(min(res.fun, history[best])), params=np.asarray(res.x),
                     history=history, n_evals=len(history))


# --------------------------------------------------------------------------- #
# Sweep
# --------------------------------------------------------------------------- #
@dataclass
class PESPoint:
    """One point on the potential energy surface."""

    R: float
    E_vqe: float
    E_fci: float
    E_hf: float

    @property
    def abs_error_mHa(self) -> float:
        """|E_vqe - E_fci| in milli-Hartree."""
        return abs(self.E_vqe - self.E_fci) * 1e3


def bond_lengths(start: float, stop: float, step: float) -> list[float]:
    """Inclusive, floating-point-safe grid, e.g. 0.30..2.50 step 0.05 -> 45 points."""
    n = int(round((stop - start) / step)) + 1
    return [round(start + i * step, 10) for i in range(n)]


def sweep(
    radii: Sequence[float],
    method: str = "COBYLA",
    maxiter: int = 500,
    log: Callable[[str], None] = print,
) -> list[PESPoint]:
    """VQE + HF + FCI at each R, warm-starting each VQE from the previous optimum."""
    points: list[PESPoint] = []
    x0: Optional[np.ndarray] = None
    for r in radii:
        h, _ = build_h2_hamiltonian(r)
        res = run_vqe(h, x0, method=method, maxiter=maxiter)
        x0 = res.params
        e_hf, e_fci = exact_energies(r)
        pt = PESPoint(r, res.energy, e_fci, e_hf)
        points.append(pt)
        log(f"  R={r:.2f} A  E_vqe={pt.E_vqe:.8f}  E_fci={pt.E_fci:.8f}  "
            f"err={pt.abs_error_mHa:.2e} mHa  ({res.n_evals} evals)")
    return points


def estimate_equilibrium(radii: Sequence[float], energies: Sequence[float]) -> tuple[float, float]:
    """Cubic-spline interpolated minimum ``(R_eq, E_min)`` of sampled VQE energies."""
    r = np.asarray(radii, dtype=float)
    e = np.asarray(energies, dtype=float)
    spline = CubicSpline(r, e)
    fine = np.linspace(r.min(), r.max(), 20001)
    vals = spline(fine)
    i = int(np.argmin(vals))
    return float(fine[i]), float(vals[i])


def write_pes_csv(points: Sequence[PESPoint], path: Path) -> None:
    """Write ``R, E_vqe, E_fci, E_hf, abs_error_mHa``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_FIELDS)
        for p in points:
            w.writerow([f"{p.R:.2f}", f"{p.E_vqe:.10f}", f"{p.E_fci:.10f}",
                        f"{p.E_hf:.10f}", f"{p.abs_error_mHa:.8f}"])


def read_pes_csv(path: Path) -> list[PESPoint]:
    """Load a CSV produced by :func:`write_pes_csv`."""
    with path.open() as fh:
        return [PESPoint(float(r["R"]), float(r["E_vqe"]), float(r["E_fci"]), float(r["E_hf"]))
                for r in csv.DictReader(fh)]


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_convergence(history: Sequence[float], e_fci: float, path: Path, r: float = EQUILIBRIUM_R) -> None:
    """Energy and error vs optimiser iteration at a single geometry."""
    from src.plotting import COLORS, plt, set_style

    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    it = np.arange(1, len(history) + 1)
    ax1.plot(it, history, color=COLORS["vqe"], label="VQE (UCCSD, COBYLA)")
    ax1.axhline(e_fci, color=COLORS["fci"], linestyle="--", label=f"FCI = {e_fci:.6f} Ha")
    ax1.set_xlabel("Function evaluation")
    ax1.set_ylabel("Energy (Ha)")
    ax1.set_title(f"VQE convergence, H$_2$ at R = {r} Å")
    ax1.legend()
    err = np.maximum(np.abs(np.asarray(history) - e_fci) * 1e3, 1e-14)  # floor only to keep log axis finite
    ax2.semilogy(it, err, color=COLORS["vqe"])
    ax2.axhline(CHEMICAL_ACCURACY_MHA, color="green", linestyle="--", label="chemical accuracy (1.6 mHa)")
    ax2.set_xlabel("Function evaluation")
    ax2.set_ylabel("|E − E$_{FCI}$| (mHa)")
    ax2.set_title("Error vs FCI")
    ax2.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_pes(points: Sequence[PESPoint], e_h_atom: float, path: Path) -> None:
    """Potential energy curve: VQE points, FCI line, HF dashed, 2xE(H) asymptote."""
    from src.plotting import COLORS, plt, set_style

    set_style()
    r = [p.R for p in points]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(r, [p.E_fci for p in points], color=COLORS["fci"], label="FCI (exact)")
    ax.plot(r, [p.E_hf for p in points], color=COLORS["hf"], linestyle="--", label="Hartree-Fock")
    ax.scatter(r, [p.E_vqe for p in points], color=COLORS["vqe"], zorder=3, s=28, label="VQE (UCCSD)")
    ax.axhline(2 * e_h_atom, color="gray", linestyle=":", label=f"2 × E(H) = {2 * e_h_atom:.4f} Ha")
    ax.set_xlabel("H–H bond length R (Å)")
    ax.set_ylabel("Energy (Ha)")
    ax.set_title("H$_2$ potential energy curve (STO-3G)")
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_error(points: Sequence[PESPoint], path: Path) -> None:
    """|E_vqe - E_fci| in mHa against R with a shaded chemical-accuracy band."""
    from src.plotting import COLORS, plt, set_style

    set_style()
    r = [p.R for p in points]
    err = np.maximum([p.abs_error_mHa for p in points], 1e-14)  # floor only to keep log axis finite
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ymin = err.min() / 10
    ax.axhspan(ymin, CHEMICAL_ACCURACY_MHA, color="green", alpha=0.12)
    ax.text(r[0], CHEMICAL_ACCURACY_MHA * 0.55, "chemical accuracy (< 1.6 mHa)", color="green",
            va="top", fontsize=10)
    ax.axhline(CHEMICAL_ACCURACY_MHA, color="green", linestyle="--", linewidth=1)
    ax.semilogy(r, err, marker="o", color=COLORS["vqe"])
    ax.set_ylim(bottom=ymin, top=max(err.max() * 3, CHEMICAL_ACCURACY_MHA * 3))
    ax.set_xlabel("H–H bond length R (Å)")
    ax.set_ylabel("|E$_{VQE}$ − E$_{FCI}$| (mHa)")
    ax.set_title("VQE error vs exact FCI")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line interface."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--r-min", type=float, default=0.30)
    p.add_argument("--r-max", type=float, default=2.50)
    p.add_argument("--r-step", type=float, default=0.05)
    p.add_argument("--method", default="COBYLA", choices=["COBYLA", "L-BFGS-B"])
    p.add_argument("--maxiter", type=int, default=500)
    p.add_argument("--target", default="qpp-cpu", help="CUDA-Q simulator target (4 qubits: CPU is fine)")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="where to write CSV/plots (default: results/, or results/quick with --quick)")
    p.add_argument("--quick", action="store_true", help="coarse sweep R=0.5..2.0 step 0.25")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    """Run convergence study + PES sweep. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    if args.quick:
        args.r_min, args.r_max, args.r_step = 0.50, 2.00, 0.25
    out_dir: Path = args.output_dir or Path("results/quick" if args.quick else "results")
    cudaq.set_target(args.target)
    print("Hardware:", describe_hardware())
    print(f"CUDA-Q: {cudaq.__version__.splitlines()[0]} | target: {args.target}")

    h, n_terms = build_h2_hamiltonian(EQUILIBRIUM_R)
    print(f"Hamiltonian at R={EQUILIBRIUM_R}: {n_terms} Pauli terms (incl. identity), {h.qubit_count} qubits")

    print(f"Convergence run at R={EQUILIBRIUM_R} A ...")
    conv = run_vqe(h, None, method=args.method, maxiter=args.maxiter)
    e_hf0, e_fci0 = exact_energies(EQUILIBRIUM_R)
    conv_err = abs(conv.energy - e_fci0) * 1e3
    print(f"  E_vqe={conv.energy:.8f}  E_fci={e_fci0:.8f}  err={conv_err:.2e} mHa in {conv.n_evals} evals")
    plot_convergence(conv.history, e_fci0, out_dir / "vqe_convergence.png")

    radii = bond_lengths(args.r_min, args.r_max, args.r_step)
    print(f"Sweeping {len(radii)} bond lengths ({radii[0]:.2f}..{radii[-1]:.2f} A)...")
    points = sweep(radii, args.method, args.maxiter)
    write_pes_csv(points, out_dir / "h2_pes.csv")
    plot_pes(points, hydrogen_atom_energy(), out_dir / "h2_pes.png")
    plot_error(points, out_dir / "h2_error.png")

    r_eq, e_min = estimate_equilibrium([p.R for p in points], [p.E_vqe for p in points])
    grid_best = min(points, key=lambda p: p.E_vqe)
    max_err = max(p.abs_error_mHa for p in points)
    summary = {
        "n_pauli_terms": n_terms, "n_points": len(points), "method": args.method,
        "convergence_R": EQUILIBRIUM_R, "convergence_E_vqe": conv.energy, "convergence_E_fci": e_fci0,
        "convergence_error_mHa": conv_err, "convergence_evals": conv.n_evals,
        "max_abs_error_mHa": max_err, "equilibrium_R_interpolated": r_eq,
        "equilibrium_E_interpolated": e_min, "grid_min_R": grid_best.R, "grid_min_E": grid_best.E_vqe,
        "all_within_chemical_accuracy": bool(max_err < CHEMICAL_ACCURACY_MHA),
        "cudaq_version": cudaq.__version__.splitlines()[0], "target": args.target,
    }
    (out_dir / "vqe_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Max |E_vqe - E_fci| over sweep: {max_err:.3e} mHa "
          f"({'within' if summary['all_within_chemical_accuracy'] else 'NOT within'} chemical accuracy)")
    print(f"VQE equilibrium (spline over grid): R = {r_eq:.4f} A, E = {e_min:.6f} Ha "
          f"[grid minimum: R={grid_best.R:.2f} A, E={grid_best.E_vqe:.6f} Ha]")
    print(f"Wrote outputs to {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
