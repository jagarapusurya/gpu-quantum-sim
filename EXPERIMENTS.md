# Benchmark and VQE experiments

## Statevector simulation

```bash
make install
make test
make controlled BENCH_ARGS="--qubits 10 14 18 --threads 1 2 --output results/controlled-smoke.json"
make controlled BENCH_ARGS="--qubits 16 18 20 22 24 --threads 1 2 8 --output results/controlled.json"
```

For a Colab T4, start with the first sweep on the T4 runtime, using the CUDA 12 wheel.
A separate GPU-only run gives the utilization sampler more time:

```bash
make controlled BENCH_ARGS="--qubits 20 24 --backends nvidia-fp32 nvidia-fp64 --repeats 100 --timeout 180 --output results/t4-profile.json"
```

Use a Linux machine with at least eight available logical CPUs for the eight-thread run. Set `--threads` to suit the host and use `--gpu` to select the NVIDIA device. The JSON records CPU affinity and the Linux CPU quota, as well as requested threads and backend versions. CPU workers are pinned to the requested number of available logical CPUs. qsim receives an explicit thread count and qpp receives the OpenMP thread settings.

| Precision | CPU | GPU |
|---|---|---|
| complex128 | CUDA-Q qpp-cpu | CUDA-Q nvidia fp64 |
| complex64 | qsim with Cirq | CUDA-Q nvidia fp32 |

Every backend receives the same seeded gate list and number of terminal samples. Workloads include GHZ, seeded random rotations with shuffled CNOT pairs, ring MaxCut QAOA, and a hardware-efficient ansatz with alternating nearest-neighbor entanglers. The defaults use three layers and one terminal shot per call. A fresh worker per point builds and warms the circuit before measuring repeated calls. Results include raw times, median latency and memory. Ratios pair rows at the same precision, workload, qubit count, layers, seed and shot count within a single run. They characterize backend configurations, including their circuit fusion, API overhead and sampling implementation.

CPU memory is peak process RSS over the worker lifetime, including imports and warm-up. GPU memory and utilization are sampled device-wide with `nvidia-smi` during the timed batch. GPU memory is a sampled peak and GPU utilization is the mean of the available observations. These counters can include other processes and can miss short-lived allocations or kernels. Check the sample count and use a quiet device with enough repetitions to sustain polling. The output records failed and skipped configurations alongside successful measurements.

### CPU measurements

The CPU run completed 48 configurations on an AMD EPYC 7763 Cloud host with a two-core quota. The numbers below are medians of five calls at 16 qubits. The raw run covers 10, 14 and 16 qubits and both one and two threads. [CSV](results/revalidation/controlled_cpu.csv) · [Raw timings and hardware metadata](results/revalidation/controlled_cpu.json)

| Workload | qpp-cpu complex128, 1 thread | qpp-cpu complex128, 2 threads | qsim complex64, 1 thread | qsim complex64, 2 threads |
|---|---:|---:|---:|---:|
| GHZ | 291.1 ms | 201.8 ms | 0.866 ms | 0.900 ms |
| Random | 1173.7 ms | 754.5 ms | 1.868 ms | 1.395 ms |
| QAOA | 3669.9 ms | 2438.8 ms | 3.115 ms | 2.260 ms |
| Hardware-efficient ansatz | 2068.3 ms | 1400.2 ms | 2.002 ms | 1.789 ms |

The controlled run recorded CPU timings only. Both NVIDIA targets were skipped because the host had no visible GPU.

### Colab Tesla T4 measurements

The matched sweep completed 72 timing configurations and produced 48 CPU-to-GPU comparisons across 10, 14 and 16 qubits. The Colab host used an Intel Xeon at 2.00 GHz. The table uses two CPU threads, a single T4 and the median of five one-shot sampling calls at 16 qubits. [Matched CSV](results/revalidation/colab_t4_matched.csv) · [Raw repeats and ratios](results/revalidation/colab_t4_matched.json)

| Circuit | qsim CPU complex64 | T4 complex64 | CPU time ÷ GPU time | qpp-cpu complex128 | T4 complex128 | CPU time ÷ GPU time |
|---|---:|---:|---:|---:|---:|---:|
| GHZ | 79.990 ms | 1.232 ms | 64.95× | 360.0 ms | 1.393 ms | 258.37× |
| Random | 1.503 ms | 4.177 ms | 0.36× | 1462.9 ms | 3.557 ms | 411.25× |
| QAOA | 8.400 ms | 4.689 ms | 1.79× | 4477.5 ms | 4.531 ms | 988.13× |
| Hardware-efficient ansatz | 1.932 ms | 2.617 ms | 0.74× | 2536.0 ms | 2.157 ms | 1175.53× |

The two-thread qsim GHZ median was 79.99 ms on Colab and 0.900 ms on the EPYC host above. These are separate host measurements. The source of the timing difference was unverified, so the Colab GHZ ratio is best read alongside the absolute latencies and the other circuits.

The 100-repeat T4-only profiling sweep covered 20 and 24 qubits. At 24 qubits, QAOA used a sampled device-memory peak of 295 MiB in complex64 and 423 MiB in complex128. Mean device utilization over 24 and 166 polls was 90.0% and 98.8%, respectively. The corresponding median call times were 31.4 ms and 213.2 ms. [Profiling CSV](results/revalidation/colab_t4_profile.csv) · [Raw profiling results](results/revalidation/colab_t4_profile.json)

## Active-space chemistry and finite-shot measurement

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 make active-space
```

The default run uses H₂ as a control, LiH with two active electrons in four orbitals, and linear BeH₂ with four active electrons in four orbitals. Each system uses STO-3G and one geometry. LiH and BeH₂ freeze one core orbital. The exact reference diagonalizes the same Hamiltonian in the relevant electron-count and spin-projection sector. Its accuracy refers to that active space and basis.

An ideal CUDA-Q UCCSD optimization prepares each state. The measurement experiment then holds those parameters fixed and repeatedly estimates its energy from finite shots. The readout model independently flips each measured bit with the specified probability. The JSON reports raw trial energies, sample standard deviations, RMSE against active-space FCI and the expected energy under the readout model.

The measurement implementation groups qubit-wise commuting Pauli terms with a greedy first-fit algorithm. It rotates to one product basis per group and reuses each shot across that group's terms. The identity coefficient contributes directly to the energy. The comparison allocates a fixed total shot budget across the settings so no two settings differ by more than one shot. Grouping reduces the number of settings. Energy error depends on covariance within each group, budget and readout noise.

The finite-shot VQE run also starts from Hartree–Fock and updates UCCSD parameters with SPSA. Each step uses two independently sampled energy probes at the largest requested shot budget, with one run per noise level. The output records the probe energies and total optimization shots, along with the exact ideal and readout-model expectations at the final parameters for evaluation. These exact expectations are excluded from the SPSA updates. Set `--shot-steps 0` to run only the fixed-state measurement comparison.

### Chemistry measurements

The fixed-state estimates below use 24 trials of 8,192 total shots per setting strategy. RMSE is relative to active-space FCI and includes sampling variation and any readout bias. [Raw energies, optimizer status and shot trials](results/revalidation/active_space.json)

| Molecule | Ideal VQE absolute error (mHa) | Measurement settings, individual → grouped | Ideal readout RMSE (mHa), individual → grouped | 2% readout RMSE (mHa), individual → grouped |
|---|---:|---:|---:|---:|
| H₂ | 5.6e-12 | 14 → 5 | 4.98 → 3.50 | 55.51 → 57.59 |
| LiH | 3.6e-10 | 104 → 24 | 8.35 → 2.68 | 44.23 → 27.14 |
| BeH₂ | 0.00067 | 60 → 13 | 11.01 → 5.36 | 52.96 → 51.56 |

For BeH₂, the ideal optimizer reached its 600-evaluation limit. After 40 finite-shot SPSA steps, the final ideal energy errors at 0% and 2% readout noise were 3.86 and 5.44 mHa for H₂, 1.00 and 0.63 mHa for LiH, and 3.23 and 4.55 mHa for BeH₂. These are single seeded optimization runs per molecule and noise level.
