# gpu-quantum-sim

This repository benchmarks statevector simulation of GHZ circuits with NVIDIA CUDA-Q on CPU (`qpp-cpu`) and GPU (`nvidia`), and runs VQE with a UCCSD ansatz on H₂/STO-3G to trace its potential energy curve against exact FCI. The largest simulation in the committed results is 30 qubits. On the GPU, the GHZ benchmark reaches 30 qubits and is 9372.1× faster than the CPU at n=21 (peak 9372.1× at n=21). Across 45 bond lengths (0.30–2.50 Å) the maximum VQE error against FCI is 5.94e-08 mHa, well within chemical accuracy (1.6 mHa).

| Headline | Value |
|---|---|
| Max qubits simulated (GHZ, any target) | 30 |
| GPU speedup at largest common n (n=21) | 9372.1× |
| Max VQE error vs FCI over the sweep | 5.94e-08 mHa |
| VQE equilibrium (spline over the 45-point grid) | R ≈ 0.735 Å, E ≈ -1.137307 Ha |
| VQE energy at R = 0.735 Å | -1.13730604 Ha (FCI -1.13730604 Ha) |

## Results

### GHZ simulation: CPU vs GPU
![GHZ runtime](results/ghz_benchmark.png)
![GPU speedup](results/ghz_speedup.png)

Median of 5 timed runs after 1 warm-up; error bars are one standard deviation. The CPU target (`qpp-cpu`) runs in
double precision (complex128) and the GPU target (`nvidia`) in single precision (complex64), so the comparison is
"each target's default fast path", not identical numerics. CPU sweep reached n=21; larger sizes were skipped by the memory estimator or `--max-qubits`/`--max-point-seconds`, not because they fail.
Raw data: [`results/ghz_benchmark.csv`](results/ghz_benchmark.csv).

### H₂ VQE (UCCSD, STO-3G, Jordan-Wigner, 4 qubits, 15 Pauli terms)
![VQE convergence](results/vqe_convergence.png)
![H2 potential energy curve](results/h2_pes.png)
![VQE error vs FCI](results/h2_error.png)

At R = 0.735 Å the optimiser converges in 90 energy evaluations. The grid minimum is at
R = 0.75 Å (E = -1.137117 Ha); the spline-interpolated minimum is the equilibrium value quoted
above (the 0.05 Å grid does not contain 0.735 Å exactly). Raw data: [`results/h2_pes.csv`](results/h2_pes.csv).

## Why this is hard
An n-qubit state needs 2ⁿ complex amplitudes, so memory doubles with every added qubit: 30 qubits is 8 GiB in
complex64 and 16 GiB in complex128, and 40 qubits would already need terabytes. Every gate also touches every
amplitude, so runtime grows exponentially too. GPUs help because the update of each amplitude pair is independent and
the workload is bound by memory bandwidth, which is where GPUs are strong. The benchmark estimates `2ⁿ × bytes` before
each run (with 25% headroom) and skips sizes that do not fit rather than crashing.

## How VQE works
1. **Molecule**: H₂ at bond length R in the STO-3G basis, solved with PySCF to get one- and two-electron integrals.
2. **Hamiltonian**: OpenFermion builds the second-quantised Hamiltonian and the Jordan-Wigner transform maps it to a
   4-qubit sum of 15 Pauli strings, converted to a `cudaq.SpinOperator`.
3. **Circuit**: start from the Hartree-Fock state (two electrons) and apply the UCCSD ansatz (`cudaq.kernels.uccsd`,
   3 parameters for 2 electrons in 4 spin-orbitals).
4. **Classical loop**: SciPy's COBYLA proposes parameters, `cudaq.observe` returns ⟨ψ(θ)|H|ψ(θ)⟩, and the loop repeats
   until convergence. In the sweep each bond length is warm-started from the previous optimum.

## Hardware used
- CPU: Intel(R) Xeon(R) CPU @ 2.00GHz (2 threads), 11.1 GB RAM available at run time
- GPU: Tesla T4 (15.0 GB VRAM, driver 580.82.07)
- Python 3.13.16, CUDA-Q Version 0.16.0 (https://github.com/NVIDIA/cuda-quantum 62fce8b862302158e0119c65e3ce57538f3af048)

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
> GPU-accelerated statevector simulation up to 30 qubits with NVIDIA CUDA-Q/cuStateVec (9372.1× speedup over CPU at n=21); VQE with a UCCSD ansatz reproduces the H₂ potential energy curve (45 bond lengths) within 5.9e-08 mHa of exact FCI (inside the 1.6 mHa chemical-accuracy threshold).
