"""Abliteration edit files: parsers and validation."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"TFQ27AK1"
MAGIC_TFQ27A01 = b"TFQ27A01"
MAGIC_TFINK2A1 = b"TFINK2A1"
MAGIC_TFABL001 = b"TFABL001"
FORMATS: tuple[str, ...] = ("TFQ27AK1", "TFQ27A01", "TFINK2A1", "TFABL001")
HEADER_BYTES = 20
SITE_MIXER = 0
SITE_MLP = 1
SITES_PER_LAYER = 2
ORTHO_TOL = 1e-4
MAX_RANK = 64
TFINK2A1_MAX_RANK = 8
TFQ27A01_RANK = 2
TFABL001_LAYERS = 40


class EditError(ValueError):
    """An edit file is malformed or fails validation."""


@dataclass(frozen=True)
class AblitEdit:
    """A parsed abliteration edit: one shared basis and a scale per site."""

    fmt: str
    hidden: int
    layers: int
    rank: int
    basis: np.ndarray  # (rank, hidden) float32, orthonormal rows
    scales: np.ndarray  # (layers, 2) float32, column 0 = mixer, 1 = MLP
    sites_per_layer: int = SITES_PER_LAYER  # physical sites; column 1 is padding if 1

    def scale(self, layer: int, site: int) -> float:
        """Return the scale of ``site`` in ``layer``."""
        return float(self.scales[layer, site])

    def site_count(self) -> int:
        """Return the number of sites the format stores (padding excluded)."""
        return self.layers * self.sites_per_layer

    def active_sites(self) -> int:
        """Return the number of sites with a non-zero scale."""
        return int(np.count_nonzero(self.scales))


def _check_orthonormal(basis: np.ndarray, fmt: str, *, gram_diagonal: bool) -> None:
    """Check the basis rows are orthonormal.

    Formats checked like their upstream loader compare the Gram diagonal
    (squared row norms) with 1; the others compare the row norms with 1.
    """
    basis64 = basis.astype(np.float64)
    gram = basis64 @ basis64.T
    for row in range(basis64.shape[0]):
        if gram_diagonal:
            diagonal = float(gram[row, row])
            if abs(diagonal - 1.0) > ORTHO_TOL:
                raise EditError(
                    f"{fmt} basis row {row} squared norm {diagonal} "
                    f"not 1 within {ORTHO_TOL}"
                )
        else:
            norm = float(np.linalg.norm(basis64[row]))
            if abs(norm - 1.0) > ORTHO_TOL:
                raise EditError(
                    f"{fmt} basis row {row} norm {norm} not 1 within {ORTHO_TOL}"
                )
    if basis64.shape[0] < 2:
        return
    np.fill_diagonal(gram, 0.0)
    for row in range(gram.shape[0]):
        dot = float(np.abs(gram[row]).max())
        if dot > ORTHO_TOL:
            raise EditError(f"{fmt} basis row {row} not orthogonal: dot {dot}")


def _check_basis(basis: np.ndarray, fmt: str, *, gram_diagonal: bool) -> None:
    if not np.all(np.isfinite(basis)):
        raise EditError(f"{fmt} basis has non-finite values")
    _check_orthonormal(basis, fmt, gram_diagonal=gram_diagonal)


def _check_scales(scales: np.ndarray, fmt: str, *, unit: bool) -> None:
    if unit:
        if not np.all(np.isfinite(scales)):
            raise EditError(f"{fmt} scales must be finite and within [0, 1]")
        if scales.min() < 0.0 or scales.max() > 1.0:
            raise EditError(f"{fmt} scales must be finite and within [0, 1]")
    else:
        if not np.all(np.isfinite(scales)):
            raise EditError(f"{fmt} scales must be finite and >= 0")
        if scales.min() < 0.0:
            raise EditError(f"{fmt} scales must be finite and >= 0")


def _check_dims(fmt: str, hidden: int, layers: int) -> None:
    if hidden == 0 or layers == 0:
        raise EditError(f"{fmt} bad shape hidden={hidden} layers={layers}")


def _check_rank(fmt: str, rank: int, max_rank: int) -> None:
    if not 1 <= rank <= max_rank:
        raise EditError(f"{fmt} bad rank {rank}, want 1..{max_rank}")


def _check_size(
    fmt: str, raw_len: int, expected: int, hidden: int, layers: int, rank: int
) -> None:
    if raw_len != expected:
        raise EditError(
            f"{fmt} size {raw_len} != expected {expected} "
            f"for hidden={hidden} layers={layers} rank={rank}"
        )


@dataclass(frozen=True)
class _Layout:
    """On-disk layout of one edit format."""

    header: struct.Struct
    fields: tuple[str, ...]
    fixed_rank: int | None
    fixed_layers: int | None
    max_rank: int
    transposed: bool
    scale_columns: int
    unit_scales: bool
    gram_diagonal: bool


def _read_edit(raw: bytes, fmt: str, layout: _Layout) -> AblitEdit:
    header_bytes = 8 + layout.header.size
    if len(raw) < header_bytes:
        raise EditError(f"{fmt} file too short: {len(raw)} bytes")
    values = dict(zip(layout.fields, layout.header.unpack_from(raw, 8), strict=True))
    hidden = values["hidden"]
    if layout.fixed_layers is None:
        layers = values["layers"]
    else:
        layers = layout.fixed_layers
    if layout.fixed_rank is None:
        rank = values["rank"]
    else:
        rank = layout.fixed_rank
    _check_dims(fmt, hidden, layers)
    _check_rank(fmt, rank, min(layout.max_rank, hidden))
    basis_values = rank * hidden
    expected = header_bytes + 4 * (basis_values + layers * layout.scale_columns)
    _check_size(fmt, len(raw), expected, hidden, layers, rank)
    body = np.frombuffer(raw, dtype="<f4", offset=header_bytes)
    if layout.transposed:
        basis = np.ascontiguousarray(
            body[:basis_values].reshape(hidden, rank).T, dtype=np.float32
        )
    else:
        basis = np.array(body[:basis_values].reshape(rank, hidden), dtype=np.float32)
    if layout.scale_columns == SITES_PER_LAYER:
        scales = np.array(
            body[basis_values:].reshape(layers, SITES_PER_LAYER), dtype=np.float32
        )
    else:
        scale_values = np.array(body[basis_values:].reshape(layers), dtype=np.float32)
        scales = np.zeros((layers, SITES_PER_LAYER), dtype=np.float32)
        scales[:, SITE_MIXER] = scale_values
    _check_scales(scales, fmt, unit=layout.unit_scales)
    _check_basis(basis, fmt, gram_diagonal=layout.gram_diagonal)
    return AblitEdit(
        fmt=fmt,
        hidden=hidden,
        layers=layers,
        rank=rank,
        basis=basis,
        scales=scales,
        sites_per_layer=layout.scale_columns,
    )


_LAYOUTS: dict[str, _Layout] = {
    "TFQ27AK1": _Layout(
        header=struct.Struct("<III"),
        fields=("hidden", "layers", "rank"),
        fixed_rank=None,
        fixed_layers=None,
        max_rank=MAX_RANK,
        transposed=False,
        scale_columns=SITES_PER_LAYER,
        unit_scales=True,
        gram_diagonal=False,
    ),
    "TFQ27A01": _Layout(
        header=struct.Struct("<II"),
        fields=("hidden", "layers"),
        fixed_rank=TFQ27A01_RANK,
        fixed_layers=None,
        max_rank=MAX_RANK,
        transposed=True,
        scale_columns=SITES_PER_LAYER,
        unit_scales=True,
        gram_diagonal=False,
    ),
    "TFINK2A1": _Layout(
        header=struct.Struct("<III"),
        fields=("hidden", "layers", "rank"),
        fixed_rank=None,
        fixed_layers=None,
        max_rank=TFINK2A1_MAX_RANK,
        transposed=True,
        scale_columns=1,
        unit_scales=False,
        gram_diagonal=True,
    ),
    "TFABL001": _Layout(
        header=struct.Struct("<II"),
        fields=("hidden", "rank"),
        fixed_rank=None,
        fixed_layers=TFABL001_LAYERS,
        max_rank=MAX_RANK,
        transposed=True,
        scale_columns=SITES_PER_LAYER,
        unit_scales=False,
        gram_diagonal=True,
    ),
}


def parse_edit(raw: bytes) -> AblitEdit:
    """Parse and validate an abliteration edit file.

    The format is selected by the first eight bytes.

    Raises:
        EditError: The magic, shape, size, basis or scales are invalid.
    """
    if len(raw) < 8:
        raise EditError(f"edit file too short: {len(raw)} bytes")
    try:
        fmt = raw[:8].decode("ascii")
    except UnicodeDecodeError:
        fmt = ""
    layout = _LAYOUTS.get(fmt)
    if layout is None:
        raise EditError(f"unknown magic {raw[:8]!r}, want one of {FORMATS}")
    return _read_edit(raw, fmt, layout)


def load_edit(path: Path) -> tuple[AblitEdit, str]:
    """Parse an edit file and return it with the SHA-256 hex digest of its bytes."""
    raw = Path(path).read_bytes()
    return parse_edit(raw), hashlib.sha256(raw).hexdigest()
