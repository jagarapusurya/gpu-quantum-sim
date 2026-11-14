PY ?= python

.PHONY: install test ghz vqe report all quick clean

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q tests

ghz:
	$(PY) src/ghz_benchmark.py $(GHZ_ARGS)

vqe:
	$(PY) src/h2_vqe.py $(VQE_ARGS)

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
