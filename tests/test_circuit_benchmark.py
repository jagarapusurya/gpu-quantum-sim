"""Check that both adapters preserve amplitudes and qubit order."""
import json
import subprocess
import sys

import cirq
import cudaq
import numpy as np
import pytest
import qsimcirq

from src.circuit_benchmark import WORKLOADS, circuit, cirq_program, cudaq_program


@pytest.mark.parametrize("workload", WORKLOADS)
def test_adapters_agree_on_statevector(workload):
    width = 5
    gates = circuit(workload, width, 3, 42)
    cudaq.set_target("qpp-cpu")
    kernel, _ = cudaq_program(width, gates)
    actual = np.asarray(cudaq.get_state(kernel))
    program, qubits = cirq_program(width, gates)
    expected = qsimcirq.QSimSimulator().simulate(
        program, qubit_order=cirq.QubitOrder.explicit(qubits[::-1])).final_state_vector
    assert abs(np.vdot(actual, expected)) == pytest.approx(1.0, abs=2e-6)


def test_qsim_worker_uses_headless_matplotlib(monkeypatch, tmp_path):
    monkeypatch.setenv("MPLBACKEND", "module://missing_inline_backend")
    output = tmp_path / "benchmark.json"
    subprocess.run(
        [sys.executable, "-m", "src.circuit_benchmark", "--backends", "qsim",
         "--workloads", "ghz", "--qubits", "4", "--threads", "1",
         "--repeats", "1", "--output", str(output)],
        check=True,
    )
    assert not json.loads(output.read_text())["errors"]
