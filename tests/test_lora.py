"""Tests for the exact LoRA pair math."""

from __future__ import annotations

import numpy as np
import pytest

from ablit_lora.lora import lora_pair

HIDDEN = 64
RANK = 4
SCALE = 0.7


def _random_basis(rng: np.random.Generator, rank: int, hidden: int) -> np.ndarray:
    """Return a random ``(rank, hidden)`` basis with orthonormal rows."""
    q, _ = np.linalg.qr(rng.standard_normal((hidden, rank)))
    return q.T.astype(np.float32)


def test_equivalence_2d() -> None:
    rng = np.random.default_rng(20261210)
    weight = rng.standard_normal((HIDDEN, 32)).astype(np.float32)
    basis = _random_basis(rng, RANK, HIDDEN)
    x = rng.standard_normal((32, 5))

    a, b = lora_pair(weight, basis, SCALE)

    assert a.shape == (RANK, 32)
    assert b.shape == (HIDDEN, RANK)
    assert a.dtype == np.float32
    assert b.dtype == np.float32
    weight64 = weight.astype(np.float64)
    basis64 = basis.astype(np.float64)
    y = weight64 @ x
    expected = y - SCALE * basis64.T @ (basis64 @ y)
    actual = (weight64 + b.astype(np.float64) @ a.astype(np.float64)) @ x
    assert np.abs(actual - expected).max() <= 1e-5 * np.abs(y).max()


def test_equivalence_3d() -> None:
    rng = np.random.default_rng(20261211)
    weight = rng.standard_normal((3, HIDDEN, 16)).astype(np.float32)
    basis = _random_basis(rng, RANK, HIDDEN)
    x = rng.standard_normal((16, 5))

    a, b = lora_pair(weight, basis, SCALE)

    assert a.shape == (3, RANK, 16)
    assert b.shape == (3, HIDDEN, RANK)
    assert np.array_equal(b[0], b[2])
    weight64 = weight.astype(np.float64)
    basis64 = basis.astype(np.float64)
    for expert in range(3):
        y = weight64[expert] @ x
        expected = y - SCALE * basis64.T @ (basis64 @ y)
        actual = (
            weight64[expert]
            + b[expert].astype(np.float64) @ a[expert].astype(np.float64)
        ) @ x
        assert np.abs(actual - expected).max() <= 1e-5 * np.abs(y).max()


def test_projection_removes_subspace() -> None:
    rng = np.random.default_rng(20261212)
    weight = rng.standard_normal((HIDDEN, 32)).astype(np.float32)
    basis = _random_basis(rng, RANK, HIDDEN)
    x = rng.standard_normal((32, 5))

    a, b = lora_pair(weight, basis, 1.0)

    projected = (
        weight.astype(np.float64) + b.astype(np.float64) @ a.astype(np.float64)
    ) @ x
    residual = basis.astype(np.float64) @ projected
    assert np.allclose(residual, 0.0, atol=1e-5)


def test_numpy_float64_scale_keeps_float32() -> None:
    rng = np.random.default_rng(20261214)
    weight2d = rng.standard_normal((HIDDEN, 32)).astype(np.float32)
    weight3d = rng.standard_normal((3, HIDDEN, 16)).astype(np.float32)
    basis = _random_basis(rng, RANK, HIDDEN)

    a2d, b2d = lora_pair(weight2d, basis, np.float64(SCALE))
    assert a2d.dtype == np.float32
    assert b2d.dtype == np.float32

    a3d, b3d = lora_pair(weight3d, basis, np.float64(SCALE))
    assert a3d.dtype == np.float32
    assert b3d.dtype == np.float32


def test_shape_mismatch_raises() -> None:
    rng = np.random.default_rng(20261213)
    weight = rng.standard_normal((HIDDEN, 32)).astype(np.float32)
    basis = _random_basis(rng, RANK, HIDDEN // 2)

    with pytest.raises(ValueError):
        lora_pair(weight, basis, SCALE)
