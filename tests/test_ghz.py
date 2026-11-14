"""GHZ correctness and benchmark-helper tests (CPU target)."""
import cudaq
import pytest

from src import ghz_benchmark as gb


@pytest.fixture(autouse=True)
def _cpu_target():
    cudaq.set_target("qpp-cpu")


@pytest.mark.parametrize("n", [3, 8])
def test_ghz_only_all_zero_and_all_one(n):
    counts = gb.check_ghz_correctness(n, shots=2000)
    assert set(counts) <= {"0" * n, "1" * n}
    assert sum(counts.values()) == 2000


def test_correctness_check_detects_bad_distribution(monkeypatch):
    class Fake:
        def __iter__(self):
            return iter(["00000000", "00000001"])

        def count(self, bits):
            return {"00000000": 1000, "00000001": 1000}[bits]

    monkeypatch.setattr(gb.cudaq, "sample", lambda *a, **k: Fake())
    with pytest.raises(AssertionError):
        gb.check_ghz_correctness(8, shots=2000)


def test_summarize_median_and_std():
    med, std = gb.summarize([1.0, 2.0, 3.0, 4.0, 100.0])
    assert med == 3.0 and std > 0
    assert gb.summarize([2.0]) == (2.0, 0.0)


def test_benchmark_runs_and_skips_when_memory_too_small():
    logs = []
    rows = gb.benchmark_target("qpp-cpu", range(4, 7), warmup=1, repeats=2, log=logs.append)
    assert [r.n for r in rows] == [4, 5, 6]
    assert all(r.median_s > 0 for r in rows)
    # a 1 KiB budget cannot hold even n=6 (1 KiB * headroom): everything is skipped
    orig = gb.memory_budget_bytes
    gb.memory_budget_bytes = lambda target: 1024
    try:
        skipped = gb.benchmark_target("qpp-cpu", range(10, 12), repeats=1, log=logs.append)
    finally:
        gb.memory_budget_bytes = orig
    assert skipped == [] and any("SKIP" in line for line in logs)


def test_csv_roundtrip_and_speedup(tmp_path):
    rows = [gb.BenchRow("qpp-cpu", 20, 2.0, 0.1, 0.01), gb.BenchRow("nvidia", 20, 0.5, 0.01, 0.005),
            gb.BenchRow("qpp-cpu", 21, 4.0, 0.1, 0.02)]
    path = tmp_path / "b.csv"
    gb.write_csv(rows, path)
    assert path.read_text().splitlines()[0] == "target,n,median_s,std_s,est_mem_gb"
    back = gb.read_csv(path)
    assert [(r.target, r.n) for r in back] == [(r.target, r.n) for r in rows]
    assert gb.speedup_table(back) == [(20, pytest.approx(4.0))]
