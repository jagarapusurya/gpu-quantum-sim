"""README generator tests with synthetic results (both GPU and no-GPU paths)."""
import json

from src import ghz_benchmark as gb
from src import h2_vqe as vq
from src import make_readme as mr


def _write_results(d, with_gpu):
    rows = [gb.BenchRow("qpp-cpu", 20, 2.0, 0.1, 0.02), gb.BenchRow("qpp-cpu", 21, 4.0, 0.1, 0.03)]
    if with_gpu:
        rows += [gb.BenchRow("nvidia", 20, 0.5, 0.0, 0.01), gb.BenchRow("nvidia", 21, 0.5, 0.0, 0.02)]
    gb.write_csv(rows, d / "ghz_benchmark.csv")
    vq.write_pes_csv([vq.PESPoint(0.7, -1.1, -1.1, -1.0), vq.PESPoint(0.8, -1.12, -1.12, -1.05)], d / "h2_pes.csv")
    (d / "vqe_summary.json").write_text(json.dumps({
        "equilibrium_R_interpolated": 0.74, "equilibrium_E_interpolated": -1.137, "grid_min_R": 0.75,
        "grid_min_E": -1.1371, "convergence_error_mHa": 1e-9, "convergence_evals": 100,
        "convergence_E_vqe": -1.1373, "convergence_E_fci": -1.1373, "n_pauli_terms": 15}))


def test_readme_without_gpu_makes_no_speedup_claim(tmp_path):
    _write_results(tmp_path, with_gpu=False)
    text = mr.render(tmp_path)
    assert "not measured" in text and "no GPU speedup claimed" in text
    assert "× faster" not in text


def test_readme_with_gpu_contextualizes_legacy_ratio(tmp_path):
    _write_results(tmp_path, with_gpu=True)
    text = mr.render(tmp_path)
    assert "legacy CPU/GPU median runtime ratio was 8.0×" in text
    assert "speedup over CPU" not in text
