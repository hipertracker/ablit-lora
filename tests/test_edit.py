"""Tests for the TFQ27AK1 edit-file parser."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from conftest import make_edit_bytes, make_edit_bytes_for, orthonormal_basis

from ablit_lora.edit import EditError, load_edit, parse_edit

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE = FIXTURES / "qwen4-ablit-u16-28.bin"
FIXTURE_GLM53 = FIXTURES / "glm53-ablit-u2024.bin"
FIXTURE_Q27 = FIXTURES / "q27-ablit-huihui.bin"
FIXTURE_INKLING = FIXTURES / "inkling2-ablit.bin"
FIXTURE_DEEPSEEK = FIXTURES / "deepseek41-abliteration-edit.bin"
FIXTURE_SHA256 = "b217df4b7082dc623b4c879c64c61817e566bd722a7b256515d82c7a47051e08"
HEADER_BYTES = 20


def _basis_from(raw: bytes, rank: int, hidden: int) -> np.ndarray:
    return np.frombuffer(
        raw, dtype="<f4", count=rank * hidden, offset=HEADER_BYTES
    ).reshape(rank, hidden)


def test_real_fixture() -> None:
    edit, sha256 = load_edit(FIXTURE)

    assert edit.hidden == 2048
    assert edit.layers == 40
    assert edit.rank == 8
    assert edit.active_sites() == 80
    assert sha256 == FIXTURE_SHA256


def test_roundtrip_synthetic() -> None:
    hidden, layers, rank = 16, 3, 2
    scales = np.array(
        [[1.0, 0.0], [0.5, 0.25], [0.0, 0.75]],
        dtype=np.float32,
    )
    raw = make_edit_bytes(hidden, layers, rank, scales)

    edit = parse_edit(raw)

    assert edit.hidden == hidden
    assert edit.layers == layers
    assert edit.rank == rank
    assert np.array_equal(edit.basis, _basis_from(raw, rank, hidden))
    assert np.array_equal(edit.scales, scales)
    assert edit.scale(1, 0) == pytest.approx(0.5)
    assert edit.scale(2, 1) == pytest.approx(0.75)
    assert edit.active_sites() == 4


def test_rejects_bad_magic() -> None:
    raw = make_edit_bytes(16, 3, 2, np.zeros((3, 2), dtype=np.float32))
    bad = b"TFQ27AK2" + raw[8:]

    with pytest.raises(EditError):
        parse_edit(bad)


def test_rejects_wrong_size() -> None:
    raw = make_edit_bytes(16, 3, 2, np.zeros((3, 2), dtype=np.float32))

    with pytest.raises(EditError):
        parse_edit(raw[:-1])
    with pytest.raises(EditError):
        parse_edit(raw + b"\x00")


def test_rejects_rank_zero_and_over_64() -> None:
    scales = np.zeros((2, 2), dtype=np.float32)

    with pytest.raises(EditError):
        parse_edit(make_edit_bytes(16, 2, 0, scales))
    with pytest.raises(EditError):
        parse_edit(make_edit_bytes(80, 2, 65, scales))


def test_rejects_non_orthonormal() -> None:
    hidden, layers, rank = 16, 3, 2
    scales = np.ones((layers, 2), dtype=np.float32)
    raw = make_edit_bytes(hidden, layers, rank, scales)
    basis = _basis_from(raw, rank, hidden).copy()
    basis[0] *= 1.01

    with pytest.raises(EditError, match="row 0"):
        parse_edit(make_edit_bytes(hidden, layers, rank, scales, basis=basis))


@pytest.mark.parametrize("bad_scale", [-0.01, 1.01])
def test_rejects_scale_out_of_range(bad_scale: float) -> None:
    scales = np.ones((3, 2), dtype=np.float32)
    scales[1, 0] = bad_scale

    with pytest.raises(EditError):
        parse_edit(make_edit_bytes(16, 3, 2, scales))


@pytest.mark.parametrize(
    "path,fmt,hidden,layers,rank",
    [
        (FIXTURE, "TFQ27AK1", 2048, 40, 8),
        (FIXTURE_GLM53, "TFQ27AK1", 4096, 45, 4),
        (FIXTURE_Q27, "TFQ27A01", 5120, 64, 2),
        (FIXTURE_INKLING, "TFINK2A1", 2304, 24, 2),
        (FIXTURE_DEEPSEEK, "TFABL001", 5120, 40, 2),
    ],
)
def test_parse_upstream_files(
    path: Path, fmt: str, hidden: int, layers: int, rank: int
) -> None:
    edit = parse_edit(path.read_bytes())

    assert edit.fmt == fmt
    assert (edit.hidden, edit.layers, edit.rank) == (hidden, layers, rank)
    basis64 = edit.basis.astype(np.float64)
    assert np.allclose(basis64 @ basis64.T, np.eye(rank), atol=1e-4)
    if fmt == "TFINK2A1":
        assert np.array_equal(edit.scales[:, 1], np.zeros(layers, dtype=np.float32))


def test_q27_layout() -> None:
    edit = parse_edit(FIXTURE_Q27.read_bytes())

    active = np.flatnonzero(np.any(edit.scales != 0.0, axis=1))
    assert active.tolist() == list(range(17, 52))
    assert np.all(edit.scales[17:52] == 1.0)
    assert np.all(edit.scales[:17] == 0.0)
    assert np.all(edit.scales[52:] == 0.0)


def _zero_scales(fmt: str, layers: int) -> np.ndarray:
    if fmt == "TFINK2A1":
        return np.zeros(layers, dtype=np.float32)
    return np.zeros((layers, 2), dtype=np.float32)


def _build_edit(
    fmt: str,
    hidden: int,
    layers: int,
    rank: int,
    scales: np.ndarray | None = None,
    basis: np.ndarray | None = None,
) -> bytes:
    if scales is None:
        scales = _zero_scales(fmt, layers)
    return make_edit_bytes_for(fmt, hidden, layers, rank, scales, basis=basis)


@pytest.mark.parametrize(
    "fmt,layers,rank",
    [("TFQ27A01", 4, 2), ("TFINK2A1", 5, 3), ("TFABL001", 40, 2)],
)
def test_transposed_basis_roundtrip(fmt: str, layers: int, rank: int) -> None:
    hidden = 32
    basis = orthonormal_basis(rank, hidden)
    if fmt == "TFINK2A1":
        scales = np.linspace(0.0, 2.0, layers, dtype=np.float32)
        expected = np.zeros((layers, 2), dtype=np.float32)
        expected[:, 0] = scales
    else:
        scales = np.linspace(0.0, 1.0, layers * 2, dtype=np.float32).reshape(layers, 2)
        expected = scales

    edit = parse_edit(
        make_edit_bytes_for(fmt, hidden, layers, rank, scales, basis=basis)
    )

    assert edit.fmt == fmt
    assert np.array_equal(edit.basis, basis)
    assert np.array_equal(edit.scales, expected)


FORMAT_CASES = [
    ("TFQ27AK1", 16, 3, 2),
    ("TFQ27A01", 16, 3, 2),
    ("TFINK2A1", 16, 3, 2),
    ("TFABL001", 16, 40, 2),
]
REJECT_CASES = [
    (fmt, hidden, layers, rank, kind)
    for fmt, hidden, layers, rank in FORMAT_CASES
    for kind in (
        "short",
        "long",
        "magic",
        "non-orthonormal",
        "non-finite",
        "scale-rule",
    )
] + [("TFINK2A1", 16, 3, 2, "rank")]


def _invalid_bytes(fmt: str, hidden: int, layers: int, rank: int, kind: str) -> bytes:
    if kind == "short":
        return _build_edit(fmt, hidden, layers, rank)[:-1]
    if kind == "long":
        return _build_edit(fmt, hidden, layers, rank) + b"\x00"
    if kind == "magic":
        return b"BADMAGIC" + _build_edit(fmt, hidden, layers, rank)[8:]
    if kind == "non-orthonormal":
        basis = orthonormal_basis(rank, hidden).copy()
        basis[0] *= 1.01
        return _build_edit(fmt, hidden, layers, rank, basis=basis)
    if kind == "non-finite":
        scales = _zero_scales(fmt, layers)
        scales.flat[0] = np.nan
        return _build_edit(fmt, hidden, layers, rank, scales=scales)
    if kind == "scale-rule":
        scales = _zero_scales(fmt, layers)
        scales.flat[0] = 1.5 if fmt in ("TFQ27AK1", "TFQ27A01") else -0.1
        return _build_edit(fmt, hidden, layers, rank, scales=scales)
    if kind == "rank":
        return _build_edit(fmt, hidden, layers, 9)
    raise AssertionError(kind)


@pytest.mark.parametrize("fmt,hidden,layers,rank,kind", REJECT_CASES)
def test_rejects(fmt: str, hidden: int, layers: int, rank: int, kind: str) -> None:
    with pytest.raises(EditError, match=fmt):
        parse_edit(_invalid_bytes(fmt, hidden, layers, rank, kind))


def test_large_scale_allowed() -> None:
    scales = np.zeros((40, 2), dtype=np.float32)
    scales[3, 1] = 3.0

    edit = parse_edit(make_edit_bytes_for("TFABL001", 16, 40, 2, scales))

    assert edit.scale(3, 1) == pytest.approx(3.0)


def _scaled_row_edit(fmt: str, norm: float) -> bytes:
    hidden, layers = 16, 40 if fmt == "TFABL001" else 3
    basis = np.eye(1, hidden, dtype=np.float32) * np.float32(norm)
    scales = _zero_scales(fmt, layers)
    return make_edit_bytes_for(fmt, hidden, layers, 1, scales, basis=basis)


@pytest.mark.parametrize("fmt", ["TFINK2A1", "TFABL001"])
def test_gram_diagonal_tolerance_like_upstream(fmt: str) -> None:
    # |norm^2 - 1| = 1.5e-4 > 1e-4 although |norm - 1| = 7.5e-5 <= 1e-4.
    with pytest.raises(EditError, match=fmt):
        parse_edit(_scaled_row_edit(fmt, 1.000075))

    assert parse_edit(_scaled_row_edit(fmt, 1.00004)).rank == 1


def test_row_norm_tolerance_kept_for_tfq27ak1() -> None:
    assert parse_edit(_scaled_row_edit("TFQ27AK1", 1.000075)).rank == 1
    with pytest.raises(EditError, match="TFQ27AK1"):
        parse_edit(_scaled_row_edit("TFQ27AK1", 1.00015))
