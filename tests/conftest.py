"""Shared helpers for the test suite."""

from __future__ import annotations

import struct
from pathlib import Path

import gguf
import numpy as np

from ablit_lora.edit import (
    MAGIC,
    MAGIC_TFABL001,
    MAGIC_TFINK2A1,
    MAGIC_TFQ27A01,
)

SEED = 20261210


def orthonormal_basis(rank: int, hidden: int) -> np.ndarray:
    """Return a random orthonormal ``(rank, hidden)`` basis from a fixed seed."""
    if rank == 0:
        return np.zeros((0, hidden), dtype=np.float32)
    rng = np.random.default_rng(SEED)
    q, _ = np.linalg.qr(rng.standard_normal((hidden, rank)))
    return q.T.astype(np.float32)


def make_edit_bytes(
    hidden: int,
    layers: int,
    rank: int,
    scales: np.ndarray,
    basis: np.ndarray | None = None,
) -> bytes:
    """Serialize a TFQ27AK1 edit file.

    A random orthonormal ``(rank, hidden)`` basis is generated from a fixed seed
    unless one is supplied.
    """
    if basis is None:
        basis = orthonormal_basis(rank, hidden)
    basis = np.ascontiguousarray(basis, dtype=np.float32)
    scales = np.ascontiguousarray(scales, dtype=np.float32)
    header = struct.pack("<8sIII", MAGIC, hidden, layers, rank)
    return header + basis.tobytes() + scales.tobytes()


def make_edit_bytes_for(
    fmt: str,
    hidden: int,
    layers: int,
    rank: int,
    scales: np.ndarray,
    basis: np.ndarray | None = None,
) -> bytes:
    """Serialize an edit file of any supported format.

    ``basis`` is given as ``(rank, hidden)`` and stored in the format's on-disk
    orientation. ``scales`` is ``(layers, 2)`` except for ``TFINK2A1``, where it
    is ``(layers,)``.
    """
    if basis is None:
        basis = orthonormal_basis(rank, hidden)
    basis = np.ascontiguousarray(basis, dtype=np.float32)
    if basis.shape != (rank, hidden):
        raise ValueError(f"basis shape {basis.shape} != {(rank, hidden)}")
    stored_basis = np.ascontiguousarray(basis.T, dtype=np.float32)
    scales = np.ascontiguousarray(scales, dtype=np.float32)
    if fmt == "TFQ27AK1":
        if scales.shape != (layers, 2):
            raise ValueError(f"scales shape {scales.shape} != {(layers, 2)}")
        header = struct.pack("<8sIII", MAGIC, hidden, layers, rank)
        return header + basis.tobytes() + scales.tobytes()
    if fmt == "TFQ27A01":
        if rank != 2 or scales.shape != (layers, 2):
            raise ValueError(f"bad TFQ27A01 rank {rank} or scales {scales.shape}")
        header = struct.pack("<8sII", MAGIC_TFQ27A01, hidden, layers)
        return header + stored_basis.tobytes() + scales.tobytes()
    if fmt == "TFINK2A1":
        if scales.shape != (layers,):
            raise ValueError(f"scales shape {scales.shape} != {(layers,)}")
        header = struct.pack("<8sIII", MAGIC_TFINK2A1, hidden, layers, rank)
        return header + stored_basis.tobytes() + scales.tobytes()
    if fmt == "TFABL001":
        if layers != 40 or scales.shape != (layers, 2):
            raise ValueError(f"bad TFABL001 layers {layers} or scales {scales.shape}")
        header = struct.pack("<8sII", MAGIC_TFABL001, hidden, rank)
        return header + stored_basis.tobytes() + scales.tobytes()
    raise ValueError(f"unknown edit format {fmt}")


BASE_ARCH = "qwen4exp"
BASE_HIDDEN = 64
BASE_LAYERS = 2
MIXER_IN = 128
EXPERT_COUNT = 4
EXPERT_IN = 32
SHEXP_IN = 32
Q8_BLOCK = 32


def _base_weights(hidden: int) -> dict[str, tuple[np.ndarray, bool]]:
    """Return deterministic base tensors as ``name -> (array, quantize_q8)``."""
    rng = np.random.default_rng(SEED + 1)

    def rand(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape).astype(np.float32)

    return {
        "blk.0.ssm_out.weight": (rand(hidden, MIXER_IN), False),
        "blk.1.attn_output.weight": (rand(hidden, MIXER_IN), True),
        "blk.0.ffn_down_exps.weight": (rand(EXPERT_COUNT, hidden, EXPERT_IN), False),
        "blk.1.ffn_down_exps.weight": (rand(EXPERT_COUNT, hidden, EXPERT_IN), False),
        "blk.0.ffn_down_shexp.weight": (rand(hidden, SHEXP_IN), True),
        "blk.1.ffn_down_shexp.weight": (rand(hidden, SHEXP_IN), True),
    }


def _write_base_shard(
    path: Path,
    arch: str,
    hidden: int,
    layers: int,
    tensors: dict[str, tuple[np.ndarray, bool]],
    with_metadata: bool,
    nextn: int | str | None = None,
) -> None:
    writer = gguf.GGUFWriter(str(path), arch)
    if with_metadata:
        writer.add_embedding_length(hidden)
        writer.add_block_count(layers)
        key = f"{arch}.nextn_predict_layers"
        if isinstance(nextn, str):
            writer.add_string(key, nextn)
        elif nextn is not None and nextn < 0:
            writer.add_int32(key, nextn)
        elif nextn is not None:
            writer.add_uint32(key, nextn)
    for name, (array, quantize) in tensors.items():
        if quantize:
            qtype = gguf.GGMLQuantizationType.Q8_0
            writer.add_tensor(
                name,
                gguf.quants.quantize(array, qtype),
                raw_dtype=qtype,
            )
        else:
            writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def make_base_gguf(
    tmp: Path,
    arch: str = BASE_ARCH,
    hidden: int = BASE_HIDDEN,
    layers: int = BASE_LAYERS,
    split: bool = False,
    name: str = "base",
    nextn: int | str | None = None,
    extra_tensors: dict[str, np.ndarray] | None = None,
) -> Path:
    """Write a tiny base GGUF and return its path.

    With ``split`` the model is two shards (layer 0 plus metadata in shard 1,
    layer 1 in shard 2) and the path of shard 1 is returned. ``layers`` only
    sets the block count metadata; ``nextn``, when given, writes
    ``<arch>.nextn_predict_layers`` (a string value is stored as a string, a
    negative one as a signed integer). ``extra_tensors`` adds float32 tensors
    and replaces a base tensor of the same name.
    """
    weights = _base_weights(hidden)
    for tensor_name, array in (extra_tensors or {}).items():
        weights[tensor_name] = (array, False)
    if not split:
        path = tmp / f"{name}.gguf"
        _write_base_shard(path, arch, hidden, layers, weights, True, nextn)
        return path
    first = tmp / f"{name}-00001-of-00002.gguf"
    second = tmp / f"{name}-00002-of-00002.gguf"
    shard_one = {k: v for k, v in weights.items() if k.startswith("blk.0.")}
    shard_two = {k: v for k, v in weights.items() if k.startswith("blk.1.")}
    _write_base_shard(first, arch, hidden, layers, shard_one, True, nextn)
    _write_base_shard(second, arch, hidden, layers, shard_two, False)
    return first


FLAT_IN = 4


def make_flat_base_gguf(
    tmp: Path,
    arch: str,
    hidden: int,
    layers: int,
    name: str = "flat",
) -> Path:
    """Write a base GGUF with ``layers`` blocks of tiny mixer and MLP tensors.

    Every block has ``ssm_out`` and ``ffn_down_shexp`` with a small input
    dimension, so a model shaped like a real one stays cheap to convert.
    """
    rng = np.random.default_rng(SEED + 3)
    tensors: dict[str, tuple[np.ndarray, bool]] = {}
    for layer in range(layers):
        for stem in ("ssm_out", "ffn_down_shexp"):
            array = rng.standard_normal((hidden, FLAT_IN)).astype(np.float32)
            tensors[f"blk.{layer}.{stem}.weight"] = (array, False)
    path = tmp / f"{name}.gguf"
    _write_base_shard(path, arch, hidden, layers, tensors, True)
    return path
