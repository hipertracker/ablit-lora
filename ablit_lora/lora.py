"""Exact LoRA pair for an abliteration output projection."""

from __future__ import annotations

import numpy as np


def lora_pair(
    weight: np.ndarray, basis: np.ndarray, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the float32 LoRA pair ``(A, B)`` for one abliterated weight.

    ``weight`` is the dequantized tensor in numpy layout: 2D ``(out, in)`` or
    3D ``(experts, out, in)``. ``basis`` is ``(rank, out)`` with orthonormal
    rows and ``scale`` is the abliteration scale. The pair satisfies
    ``weight + B @ A == (I - scale * basis.T @ basis) @ weight``.

    Returns:
        ``A`` of shape ``(rank, in)`` or ``(experts, rank, in)`` and ``B`` of
        shape ``(out, rank)`` or ``(experts, out, rank)``; ``B`` is the same
        matrix for every expert.

    Raises:
        ValueError: ``weight`` is not 2D or 3D, or its output dimension differs
            from the basis.
    """
    if weight.ndim not in (2, 3):
        raise ValueError(f"weight must be 2D or 3D, got shape {weight.shape}")
    if weight.shape[-2] != basis.shape[1]:
        raise ValueError(
            f"weight output dim {weight.shape[-2]} != basis hidden {basis.shape[1]}"
        )
    weight32 = np.asarray(weight, dtype=np.float32)
    basis32 = np.asarray(basis, dtype=np.float32)
    # Cast the scale so a NumPy float64 scalar cannot widen ``B`` (NEP 50).
    b2d = np.ascontiguousarray(basis32.T * np.float32(-scale))
    if weight32.ndim == 2:
        return np.ascontiguousarray(basis32 @ weight32), b2d
    experts = weight32.shape[0]
    a = np.einsum("ro,eoi->eri", basis32, weight32)
    b = np.broadcast_to(b2d, (experts, *b2d.shape)).copy()
    return np.ascontiguousarray(a), b
