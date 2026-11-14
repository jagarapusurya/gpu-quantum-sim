"""Tests for the statevector memory estimator (pure Python, no CUDA-Q needed)."""
import pytest

from src.hardware import (GB, estimate_statevector_bytes, estimate_statevector_gb,
                          fits_in_memory)


def test_complex64_and_complex128_sizes():
    assert estimate_statevector_bytes(10, "fp32") == 2**10 * 8
    assert estimate_statevector_bytes(10, "fp64") == 2**10 * 16


def test_known_values_in_gib():
    assert estimate_statevector_gb(30, "fp32") == pytest.approx(8.0)
    assert estimate_statevector_gb(30, "fp64") == pytest.approx(16.0)


def test_doubles_with_each_qubit():
    assert estimate_statevector_bytes(21, "fp64") == 2 * estimate_statevector_bytes(20, "fp64")


def test_fits_and_skips():
    avail = 4 * GB
    assert fits_in_memory(25, "fp64", avail)            # 0.5 GiB * 1.25
    assert not fits_in_memory(30, "fp64", avail)        # 16 GiB
    assert not fits_in_memory(10, "fp64", None)         # unknown memory -> skip
    assert fits_in_memory(28, "fp32", 2 * GB, headroom=1.0)  # exactly 2 GiB
    assert not fits_in_memory(28, "fp32", 2 * GB, headroom=1.01)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        estimate_statevector_bytes(5, "fp16")
    with pytest.raises(ValueError):
        estimate_statevector_bytes(-1, "fp32")
