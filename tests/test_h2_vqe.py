"""H2 VQE tests: Hamiltonian size, JW ordering, accuracy vs FCI, helpers."""
import cudaq
import numpy as np
import pytest

from src import h2_vqe as vq


@pytest.fixture(autouse=True)
def _cpu_target():
    cudaq.set_target("qpp-cpu")


def test_pauli_term_count_is_15():
    h, n_terms = vq.build_h2_hamiltonian(0.735)
    assert n_terms == 15
    assert h.term_count == 15
    assert h.qubit_count == 4


def test_hartree_fock_state_reproduces_pyscf_hf_energy():
    """Zero UCCSD angles must give exactly the HF energy (checks JW ordering + conversion)."""
    h, _ = vq.build_h2_hamiltonian(0.735)
    e_hf, _ = vq.exact_energies(0.735)
    assert vq.energy(h, np.zeros(vq.n_uccsd_parameters())) == pytest.approx(e_hf, abs=1e-8)


def test_uccsd_parameter_count():
    assert vq.n_uccsd_parameters() == 3


def test_vqe_at_equilibrium_within_chemical_accuracy():
    h, _ = vq.build_h2_hamiltonian(0.735)
    res = vq.run_vqe(h)
    _, e_fci = vq.exact_energies(0.735)
    assert abs(res.energy - e_fci) * 1e3 < vq.CHEMICAL_ACCURACY_MHA
    assert res.energy == pytest.approx(-1.1373060, abs=1e-6)
    assert res.energy < vq.exact_energies(0.735)[0]  # correlation energy recovered
    assert len(res.history) == res.n_evals > 1


def test_warm_start_sweep_two_points():
    pts = vq.sweep([0.7, 0.8], log=lambda *_: None)
    assert all(p.abs_error_mHa < vq.CHEMICAL_ACCURACY_MHA for p in pts)


def test_bond_length_grid_matches_spec():
    grid = vq.bond_lengths(0.30, 2.50, 0.05)
    assert len(grid) == 45 and grid[0] == 0.30 and grid[-1] == 2.50


def test_equilibrium_estimator_on_parabola():
    r = np.arange(0.5, 1.0, 0.05)
    e = (r - 0.7351) ** 2 - 1.137
    r_eq, e_min = vq.estimate_equilibrium(r, e)
    assert r_eq == pytest.approx(0.7351, abs=1e-3)
    assert e_min == pytest.approx(-1.137, abs=1e-5)


def test_csv_roundtrip(tmp_path):
    pts = [vq.PESPoint(0.7, -1.1, -1.1000001, -1.0), vq.PESPoint(0.8, -1.12, -1.12, -1.05)]
    path = tmp_path / "pes.csv"
    vq.write_pes_csv(pts, path)
    assert path.read_text().splitlines()[0] == "R,E_vqe,E_fci,E_hf,abs_error_mHa"
    back = vq.read_pes_csv(path)
    assert back[0].abs_error_mHa == pytest.approx(1e-4, rel=1e-3)
