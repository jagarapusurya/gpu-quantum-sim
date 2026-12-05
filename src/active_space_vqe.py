"""Active-space UCCSD and repeated finite-shot energy estimates with readout noise."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
import time

import cudaq
import numpy as np
from openfermion import MolecularData, get_fermion_operator, get_number_preserving_sparse_operator, jordan_wigner
from openfermionpyscf import run_pyscf
from pyscf import lib
from scipy.optimize import minimize

from src.h2_vqe import qubit_operator_to_spin_operator
from src.hardware import describe_hardware

# Molecule: (distance in angstroms, frozen occupied spatial orbitals, active orbitals).
SYSTEMS = {"h2": (0.735, 0, 2), "lih": (1.60, 1, 4), "beh2": (1.33, 1, 4)}
BASES = {
    "X": np.array([[1, 1], [1, -1]]) / np.sqrt(2),
    "Y": np.array([[1, -1j], [1, 1j]]) / np.sqrt(2),
    "Z": np.eye(2),
}


@cudaq.kernel
def ansatz(parameters: list[float], electrons: int, width: int):
    q = cudaq.qvector(width)
    for i in range(electrons):
        x(q[i])
    cudaq.kernels.uccsd(q, parameters, electrons, width)


def build_system(name, distance):
    _, frozen, orbitals = SYSTEMS[name]
    atoms = {"h2": ["H", "H"], "lih": ["Li", "H"], "beh2": ["Be", "H", "H"]}[name]
    positions = [0, distance] if len(atoms) == 2 else [0, -distance, distance]
    geometry = [(atom, (0, 0, z)) for atom, z in zip(atoms, positions)]
    with tempfile.TemporaryDirectory() as directory:
        mol = MolecularData(geometry, "sto-3g", 1, data_directory=directory)
        mol = run_pyscf(mol, run_scf=True)
        if not mol._pyscf_data["scf"].converged:
            raise RuntimeError(f"RHF failed to converge for {name} at {distance} Å")
        active = mol.get_molecular_hamiltonian(occupied_indices=list(range(frozen)),
                                               active_indices=list(range(frozen, frozen + orbitals)))
        electrons = int(mol.n_electrons) - 2 * frozen
        width = 2 * orbitals
    fermion = get_fermion_operator(active)
    sector = get_number_preserving_sparse_operator(fermion, width, electrons, spin_preserving=True)
    reference = float(np.linalg.eigvalsh(sector.toarray())[0])
    operator = jordan_wigner(fermion)
    operator.compress(abs_tol=1e-12)
    return operator, electrons, width, reference, sector.shape[0]


def measurement_groups(terms, grouped=True):
    """First-fit qubit-wise commuting groups. Each group shares one product basis."""
    groups = []
    ordered = sorted(((t, float(c.real)) for t, c in terms.items() if t),
                     key=lambda item: (-len(item[0]), item[0]))
    for term, coefficient in ordered:
        for basis, members in groups if grouped else ():
            if all(basis.get(qubit, pauli) == pauli for qubit, pauli in term):
                basis.update(term)
                members.append((term, coefficient))
                break
        else:
            groups.append((dict(term), [(term, coefficient)]))
    return groups


def measurement_distributions(state, width, groups):
    """Return ideal outcome probabilities and a Pauli mask for every term."""
    indices = np.arange(1 << width)
    parity = np.array([i.bit_count() % 2 for i in range(len(indices))])
    for basis, members in groups:
        # CUDA-Q uses qubit zero as the least significant statevector bit.
        rotated = np.asarray(state).reshape((2,) * width)
        for qubit, pauli in basis.items():
            axis = width - 1 - qubit
            rotated = np.moveaxis(rotated, axis, 0)
            rotated = np.tensordot(BASES[pauli], rotated, axes=1)
            rotated = np.moveaxis(rotated, 0, axis)
        probabilities = np.abs(rotated.ravel()) ** 2
        masks = [(sum(1 << q for q, _ in term), coeff) for term, coeff in members]
        observable = sum(coeff * (1 - 2 * parity[indices & mask]) for mask, coeff in masks)
        yield probabilities / probabilities.sum(), masks, observable


def estimate_trials(distributions, identity, width, budget, noise, trials, rng):
    estimates = np.full(trials, identity)
    minimum, remainder = divmod(budget, len(distributions))
    for index, (probabilities, _, observable) in enumerate(distributions):
        shots = minimum + (index < remainder)
        outcomes = rng.choice(len(probabilities), size=(trials, shots), p=probabilities)
        if noise:
            for q in range(width):
                outcomes ^= (rng.random(outcomes.shape) < noise).astype(np.int64) << q
        estimates += observable[outcomes].mean(axis=1)
    return estimates


def expected_energy(distributions, identity, width, noise):
    indices = np.arange(1 << width)
    parity = np.array([i.bit_count() % 2 for i in range(len(indices))])
    return identity + sum(
        coefficient * (1 - 2 * noise)**mask.bit_count()
        * (probabilities @ (1 - 2 * parity[indices & mask]))
        for probabilities, masks, _ in distributions for mask, coefficient in masks
    )


def shot_vqe(operator, electrons, width, initial, shots, steps, noise, rng):
    """Optimize measured energy with two independent SPSA probes per step."""
    groups = measurement_groups(operator.terms)
    identity = float(operator.terms.get((), 0).real)
    theta = initial.copy()
    trace = []
    tail = []

    def distributions(parameters):
        state = np.asarray(cudaq.get_state(ansatz, parameters.tolist(), electrons, width))
        return list(measurement_distributions(state, width, groups))

    def sample_energy(parameters):
        return float(estimate_trials(distributions(parameters), identity, width,
                                     shots, noise, 1, rng)[0])

    for step in range(1, steps + 1):
        direction = rng.choice([-1.0, 1.0], size=theta.shape)
        perturbation = 0.15 / step**0.101
        rate = 0.16 / (step + max(1, steps // 10))**0.602
        plus = sample_energy(theta + perturbation * direction)
        minus = sample_energy(theta - perturbation * direction)
        gradient = (plus - minus) / (2 * perturbation) * direction
        theta -= rate * gradient
        trace.append([plus, minus])
        if step > steps * 0.8:
            tail.append(theta.copy())

    final_theta = np.mean(tail, axis=0)
    final = distributions(final_theta)
    return dict(readout_flip_probability=noise, shots_per_energy=shots, steps=steps,
                total_optimization_shots=2 * steps * shots, final_parameters=final_theta.tolist(),
                initial_expected_ha=float(expected_energy(distributions(initial), identity, width, noise)),
                final_expected_ha=float(expected_energy(final, identity, width, noise)),
                final_ideal_ha=float(expected_energy(final, identity, width, 0)),
                probe_energies_ha=trace)


def experiment(name, distance, args):
    operator, electrons, width, reference, sector_dimension = build_system(name, distance)
    hamiltonian = qubit_operator_to_spin_operator(operator, width)
    parameters = np.zeros(cudaq.kernels.uccsd_num_parameters(electrons, width))

    def objective(theta):
        return float(cudaq.observe(ansatz, hamiltonian, theta.tolist(), electrons, width).expectation())

    hf = objective(parameters)
    start = time.perf_counter()
    result = minimize(objective, parameters, method="COBYLA",
                      options={"maxiter": args.max_evals, "rhobeg": 0.15, "tol": 1e-8})
    elapsed = time.perf_counter() - start
    state = np.asarray(cudaq.get_state(ansatz, result.x.tolist(), electrons, width))
    identity = float(operator.terms.get((), 0).real)
    rows = []
    for grouped in (False, True):
        groups = measurement_groups(operator.terms, grouped)
        distributions = list(measurement_distributions(state, width, groups))
        reconstructed = identity + sum(float(p @ observable) for p, _, observable in distributions)
        if abs(reconstructed - result.fun) > 1e-8:
            raise RuntimeError(f"Pauli measurement reconstruction disagrees with CUDA-Q for {name}")
        for budget in args.shots:
            if budget < len(groups):
                raise ValueError(f"shot budget {budget} is smaller than {len(groups)} measurement settings")
            for noise in args.noise:
                seed = np.random.SeedSequence([args.seed, int(grouped), budget, round(noise * 1e9)])
                energies = estimate_trials(distributions, identity, width, budget, noise,
                                            args.trials, np.random.default_rng(seed))
                exact_noisy = expected_energy(distributions, identity, width, noise)
                rows.append(dict(grouped=grouped, settings=len(groups), total_shots=budget,
                                 readout_flip_probability=noise, trials=args.trials,
                                 mean_ha=float(energies.mean()), std_ha=float(energies.std(ddof=1)),
                                 expected_ha=float(exact_noisy),
                                 rmse_vs_fci_mha=float(np.sqrt(np.mean((energies - reference)**2)) * 1000),
                                 trial_energies_ha=energies.tolist()))
    shot_optimization = []
    if args.shot_steps:
        for noise in args.noise:
            seed = np.random.SeedSequence([args.seed, 2, round(noise * 1e9)])
            sampled = shot_vqe(operator, electrons, width, parameters, max(args.shots),
                               args.shot_steps, noise, np.random.default_rng(seed))
            sampled["final_ideal_abs_error_mha"] = abs(sampled["final_ideal_ha"] - reference) * 1000
            shot_optimization.append(sampled)
    return dict(molecule=name, distance_angstrom=distance, basis="sto-3g", frozen_orbitals=SYSTEMS[name][1],
                active_electrons=electrons, active_orbitals=width // 2, qubits=width,
                sector_dimension=sector_dimension, pauli_terms=len(operator.terms), hf_ha=hf,
                active_fci_ha=reference, ideal_vqe_ha=float(result.fun),
                ideal_abs_error_mha=abs(float(result.fun) - reference) * 1000,
                optimizer_success=bool(result.success), optimizer_message=str(result.message),
                evaluations=int(result.nfev), optimization_s=elapsed, parameters=result.x.tolist(),
                measurement_experiments=rows, shot_optimization=shot_optimization)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--molecules", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    parser.add_argument("--distance", type=float, help="override default bond length in angstroms")
    parser.add_argument("--shots", nargs="+", type=int, default=[2048, 8192], help="total shots per trial")
    parser.add_argument("--noise", nargs="+", type=float, default=[0, 0.02])
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-evals", type=int, default=600)
    parser.add_argument("--shot-steps", type=int, default=40, help="SPSA steps per noise level, 0 skips")
    parser.add_argument("--output", type=Path, default=Path("results/active_space.json"))
    args = parser.parse_args()
    if (args.shot_steps < 0 or args.trials < 2 or min(args.shots) < 1 or args.seed < 0 or args.threads < 1 or args.max_evals < 1
            or any(not 0 <= p <= 0.5 for p in args.noise)
            or (args.distance is not None and not 0 < args.distance < float("inf"))):
        parser.error("invalid distance, shots, trials, noise, seed, thread or evaluation count")
    lib.num_threads(args.threads)
    cudaq.set_target("qpp-cpu")
    results = []
    for molecule in dict.fromkeys(args.molecules):
        result = experiment(molecule, args.distance or SYSTEMS[molecule][0], args)
        results.append(result)
        print(f"{molecule}: {result['qubits']} qubits, {result['ideal_abs_error_mha']:.3f} mHa vs active-space FCI, "
              f"{result['evaluations']} evaluations", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"seed": args.seed, "pyscf_threads": args.threads,
                                       "hardware": describe_hardware(),
                                       "packages": {name: version(name) for name in ("scipy", "pyscf", "openfermion")},
                                       "max_evals": args.max_evals,
                                       "cudaq_version": cudaq.__version__.splitlines()[0],
                                       "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
