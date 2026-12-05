PY ?= python
CUDA_WHEEL ?= cuda-quantum-cu12

.PHONY: install test ghz vqe report all quick clean controlled active-space

install:
	$(PY) -m pip install $(CUDA_WHEEL)==0.16.0.post1 -r requirements.txt

test:
	$(PY) -m pytest -q tests

ghz:
	$(PY) src/ghz_benchmark.py $(GHZ_ARGS)

vqe:
	$(PY) src/h2_vqe.py $(VQE_ARGS)

controlled:
	$(PY) -m src.circuit_benchmark $(BENCH_ARGS)

active-space:
	$(PY) -m src.active_space_vqe $(ACTIVE_ARGS)

report:
	$(PY) src/make_readme.py

# Full pipeline: install, test, both experiments, regenerate every plot and the README.
all: install test ghz vqe report

# Reduced run (under 2 minutes on CPU); writes to results/quick/, leaves results/ untouched.
quick:
	$(PY) src/ghz_benchmark.py --quick
	$(PY) src/h2_vqe.py --quick

clean:
	rm -rf results/quick .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
