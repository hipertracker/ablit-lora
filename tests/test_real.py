"""Check a converted adapter against the real base weights it was built from.

Opt-in: run with ``-m real`` and set ``ABLIT_BASE`` (any shard of the base GGUF),
``ABLIT_ADAPTER`` (the converted adapter) and ``ABLIT_EDIT`` (the edit file).
"""

from __future__ import annotations

import os
from pathlib import Path

import gguf
import numpy as np
import pytest

from ablit_lora.arch import BLOCK_PREFIX, WEIGHT_SUFFIX, Target, resolve
from ablit_lora.edit import load_edit
from ablit_lora.gguf_io import open_base

ENV_VARS = ("ABLIT_BASE", "ABLIT_ADAPTER", "ABLIT_EDIT")
F16_TOLERANCE = 2e-3
PROBE_COLUMNS = 4

pytestmark = [
    pytest.mark.real,
    pytest.mark.skipif(
        any(not os.environ.get(name) for name in ENV_VARS),
        reason=f"set {', '.join(ENV_VARS)} to check a real adapter",
    ),
]


@pytest.fixture(scope="module")
def real():
    edit, _ = load_edit(Path(os.environ["ABLIT_EDIT"]))
    base = open_base(Path(os.environ["ABLIT_BASE"]))
    adapter = {
        t.name: np.asarray(t.data, dtype=np.float64)
        for t in gguf.GGUFReader(os.environ["ABLIT_ADAPTER"]).tensors
    }
    plan = resolve(base.arch, base.names, edit, allow_approximate=True)
    _check_factor_ranks(base, adapter, plan.targets)
    return edit, base, adapter, _first_target_per_stem(plan.targets)


def _check_factor_ranks(base, adapter, targets: list[Target]) -> None:
    """Fail by name if any planned target's A or B has the wrong number of axes."""
    for target in targets:
        expected = base.ndim(target.tensor)
        for suffix in (".lora_a", ".lora_b"):
            stored = adapter[f"{target.tensor}{suffix}"].ndim
            if stored != expected:
                raise AssertionError(
                    f"{target.tensor}{suffix}: adapter has {stored} axes, "
                    f"base tensor has {expected}"
                )


def _stem(tensor: str) -> str:
    """Everything between ``blk.<layer>.`` and ``.weight``."""
    body = tensor.removeprefix(BLOCK_PREFIX).removesuffix(WEIGHT_SUFFIX)
    return body.split(".", 1)[1]


def _first_target_per_stem(targets: list[Target]) -> list[Target]:
    lowest: dict[str, Target] = {}
    for target in targets:
        stem = _stem(target.tensor)
        if stem not in lowest or target.layer < lowest[stem].layer:
            lowest[stem] = target
    return list(lowest.values())


def _probe_experts(count: int) -> list[int]:
    return sorted({0, count // 2, count - 1})


def _assert_delta(weight, a, b, basis, scale, rng) -> None:
    """Compare the adapter's own contribution B(Ax) with -s QᵀQ(Wx).

    The tolerance is relative to the size of that delta, so a missing or
    zeroed edit cannot hide behind a large base output.
    """
    x = rng.standard_normal((weight.shape[1], PROBE_COLUMNS))
    wx = weight @ x
    expected = -scale * basis.T @ (basis @ wx)
    actual = b @ (a @ x)
    assert np.abs(actual - expected).max() <= F16_TOLERANCE * np.abs(expected).max()


def _targets_of_rank(real, ndim: int) -> list[Target]:
    """Return the first-layer targets whose adapter ``lora_a`` has ``ndim`` axes."""
    _, _, adapter, targets = real
    chosen = [t for t in targets if adapter[f"{t.tensor}.lora_a"].ndim == ndim]
    if not chosen:
        pytest.skip(f"plan has no target with a {ndim}D weight")
    return chosen


def test_real_equivalence_2d(real) -> None:
    edit, base, adapter, _ = real
    basis = edit.basis.astype(np.float64)
    for target in _targets_of_rank(real, 2):
        try:
            _assert_delta(
                base.load(target.tensor).astype(np.float64),
                adapter[f"{target.tensor}.lora_a"],
                adapter[f"{target.tensor}.lora_b"],
                basis,
                target.scale,
                np.random.default_rng(target.layer),
            )
        except AssertionError as exc:
            raise AssertionError(f"{target.tensor}: projection mismatch") from exc


def test_real_equivalence_experts(real) -> None:
    edit, base, adapter, _ = real
    basis = edit.basis.astype(np.float64)
    for target in _targets_of_rank(real, 3):
        weights = base.load(target.tensor)
        a = adapter[f"{target.tensor}.lora_a"]
        b = adapter[f"{target.tensor}.lora_b"]
        for expert in _probe_experts(weights.shape[0]):
            try:
                _assert_delta(
                    weights[expert].astype(np.float64),
                    a[expert],
                    b[expert],
                    basis,
                    target.scale,
                    np.random.default_rng(expert),
                )
            except AssertionError as exc:
                raise AssertionError(
                    f"{target.tensor} expert {expert}: projection mismatch"
                ) from exc
