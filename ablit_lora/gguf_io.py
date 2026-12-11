"""Reading base GGUF models (including split ones) and writing LoRA adapters."""

from __future__ import annotations

import os
import re
import struct
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import gguf
import numpy as np

SHARD_PATTERN = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$")
PART_SUFFIX = ".part"
LORA_A_SUFFIX = ".lora_a"
LORA_B_SUFFIX = ".lora_b"
ADAPTER_KIND = "lora"
KEY_ARCHITECTURE = "general.architecture"
KEY_EMBEDDING = "{arch}.embedding_length"
KEY_BLOCKS = "{arch}.block_count"
KEY_NEXTN = "{arch}.nextn_predict_layers"
DTYPES: dict[str, type[np.floating]] = {"f16": np.float16, "f32": np.float32}


def shard_paths(path: Path) -> list[Path]:
    """Return every shard of a split GGUF in order, or ``[path]`` for a plain file.

    Raises:
        ValueError: A sibling shard of a split model is missing.
    """
    path = Path(path)
    match = SHARD_PATTERN.match(path.name)
    if match is None:
        return [path]
    width = len(match["index"])
    index = int(match["index"])
    total = int(match["total"])
    if not 1 <= index <= total:
        raise ValueError(f"{path.name}: shard index {index} is outside 1..{total}")
    if not path.is_file():
        raise ValueError(f"GGUF shard not found: {path}")
    shards = [
        path.with_name(f"{match['stem']}-{i:0{width}d}-of-{match['total']}.gguf")
        for i in range(1, total + 1)
    ]
    missing = [shard.name for shard in shards if not shard.is_file()]
    if missing:
        raise ValueError(f"missing GGUF shards: {', '.join(missing)}")
    return shards


HOST_ENDIAN = (
    gguf.GGUFEndian.LITTLE if sys.byteorder == "little" else gguf.GGUFEndian.BIG
)


# What the gguf reader raises when a header or key-value table is cut short or
# inconsistent; it does not translate them itself.
MALFORMED_GGUF_ERRORS = (
    IndexError,
    KeyError,
    ValueError,
    TypeError,
    OverflowError,
    EOFError,
    UnicodeDecodeError,
    struct.error,
)
INTEGER_TYPES = frozenset(
    {
        gguf.GGUFValueType.UINT8,
        gguf.GGUFValueType.INT8,
        gguf.GGUFValueType.UINT16,
        gguf.GGUFValueType.INT16,
        gguf.GGUFValueType.UINT32,
        gguf.GGUFValueType.INT32,
        gguf.GGUFValueType.UINT64,
        gguf.GGUFValueType.INT64,
    }
)


def _open_reader(path: Path) -> gguf.GGUFReader:
    try:
        reader = gguf.GGUFReader(str(path))
    except MALFORMED_GGUF_ERRORS as exc:
        raise ValueError(
            f"{path.name}: not a readable GGUF file ({type(exc).__name__}: {exc})"
        ) from exc
    if reader.endianess != HOST_ENDIAN:
        raise ValueError(
            f"{path.name}: {reader.endianess.name.lower()}-endian GGUF on a "
            f"{HOST_ENDIAN.name.lower()}-endian host is not supported"
        )
    return reader


def _field_string(reader: gguf.GGUFReader, key: str, path: Path) -> str:
    field = reader.fields.get(key)
    if field is None:
        raise ValueError(f"{path.name}: missing GGUF key {key}")
    return bytes(field.parts[field.data[0]]).decode()


def _field_int(reader: gguf.GGUFReader, key: str, path: Path) -> int:
    """Return the scalar integer GGUF key ``key``, rejecting any other type."""
    field = reader.fields.get(key)
    if field is None:
        raise ValueError(f"{path.name}: missing GGUF key {key}")
    if len(field.types) != 1 or field.types[0] not in INTEGER_TYPES:
        kinds = ", ".join(kind.name for kind in field.types)
        raise ValueError(f"{path.name}: GGUF key {key} is {kinds}, want an integer")
    if len(field.data) != 1:
        raise ValueError(
            f"{path.name}: GGUF key {key} holds {len(field.data)} values, want 1"
        )
    payload = field.parts[field.data[0]]
    if payload.size != 1:
        raise ValueError(
            f"{path.name}: GGUF key {key} holds {payload.size} elements, want 1"
        )
    return int(payload[0])


def _field_int_or(reader: gguf.GGUFReader, key: str, path: Path, default: int) -> int:
    if key not in reader.fields:
        return default
    return _field_int(reader, key, path)


def _require_range(
    path: Path, key: str, value: int, low: int, high: int | None = None
) -> None:
    """Raise unless ``low <= value`` (and ``value < high`` when given)."""
    if value < low or (high is not None and value >= high):
        bound = f">= {low}" if high is None else f"in {low}..{high - 1}"
        raise ValueError(f"{path.name}: GGUF key {key} is {value}, want {bound}")


class BaseModel:
    """A base GGUF model, possibly split over several shard files."""

    def __init__(self, shards: list[Path]) -> None:
        self.files = shards
        first = _open_reader(shards[0])
        self.arch = _field_string(first, KEY_ARCHITECTURE, shards[0])
        key_hidden = KEY_EMBEDDING.format(arch=self.arch)
        key_blocks = KEY_BLOCKS.format(arch=self.arch)
        key_nextn = KEY_NEXTN.format(arch=self.arch)
        self.hidden = _field_int(first, key_hidden, shards[0])
        _require_range(shards[0], key_hidden, self.hidden, 1)
        self.layers = _field_int(first, key_blocks, shards[0])
        _require_range(shards[0], key_blocks, self.layers, 1)
        self.nextn_layers = _field_int_or(first, key_nextn, shards[0], 0)
        _require_range(shards[0], key_nextn, self.nextn_layers, 0, self.layers)
        self._tensors: dict[str, gguf.ReaderTensor] = {}
        for shard, reader in zip(
            shards, [first, *(_open_reader(s) for s in shards[1:])], strict=True
        ):
            for tensor in reader.tensors:
                if tensor.name in self._tensors:
                    raise ValueError(f"{shard.name}: duplicate tensor {tensor.name}")
                self._tensors[tensor.name] = tensor

    @property
    def names(self) -> set[str]:
        """Names of all tensors across every shard."""
        return set(self._tensors)

    def shape(self, name: str) -> tuple[int, ...]:
        """Return the numpy-layout shape of tensor ``name`` without reading it."""
        return tuple(int(dim) for dim in reversed(self._tensors[name].shape))

    def ndim(self, name: str) -> int:
        """Return the number of dimensions of tensor ``name`` without reading it."""
        return len(self._tensors[name].shape)

    def load(self, name: str) -> np.ndarray:
        """Return tensor ``name`` as float32 in numpy layout, dequantizing if needed."""
        tensor = self._tensors[name]
        data = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        return np.asarray(data, dtype=np.float32)


def open_base(path: Path) -> BaseModel:
    """Open a base GGUF given any one of its shard files."""
    return BaseModel(shard_paths(path))


def _cast_finite(
    array: np.ndarray, np_dtype: type[np.floating], name: str
) -> np.ndarray:
    """Cast ``array`` to ``np_dtype`` and raise if the cast produced inf or NaN."""
    with np.errstate(over="ignore", invalid="ignore"):
        cast = array.astype(np_dtype)
    if not np.all(np.isfinite(cast)):
        hint = " (use --dtype f32)" if np_dtype is np.float16 else ""
        raise ValueError(
            f"{name}: values do not fit in {np.dtype(np_dtype).name}{hint}"
        )
    return cast


def _discard_stage(part: Path) -> None:
    """Remove the staging name of a published adapter, warning if that fails."""
    try:
        part.unlink(missing_ok=True)
    except OSError as exc:
        print(
            f"warning: adapter written, but could not remove {part}: {exc}",
            file=sys.stderr,
        )


def write_adapter(
    out: Path,
    arch: str,
    rank: int,
    pairs: Iterable[tuple[str, np.ndarray, np.ndarray]],
    meta: dict[str, str | float],
    dtype: Literal["f16", "f32"],
    force: bool = False,
) -> int:
    """Write a LoRA adapter GGUF and return its size in bytes.

    ``pairs`` yields ``(weight tensor name, A, B)`` in numpy layout; they are
    consumed lazily. The file is written to a uniquely named ``*.part`` file in
    the destination directory and published on success; only that file is removed
    if anything fails. Without ``force`` an existing ``out`` is never replaced.

    Raises:
        FileExistsError: ``out`` exists and ``force`` is false.
    """
    out = Path(out)
    np_dtype = DTYPES[dtype]
    fd, part_name = tempfile.mkstemp(
        prefix=f".{out.name}.", suffix=PART_SUFFIX, dir=out.parent
    )
    os.close(fd)
    part = Path(part_name)
    writer: gguf.GGUFWriter | None = None
    try:
        writer = gguf.GGUFWriter(str(part), arch)
        writer.add_type(gguf.GGUFType.ADAPTER)
        writer.add_string(gguf.Keys.Adapter.TYPE, ADAPTER_KIND)
        writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(rank))
        for key, value in meta.items():
            if isinstance(value, str):
                writer.add_string(key, value)
            else:
                writer.add_float32(key, value)
        for name, a, b in pairs:
            writer.add_tensor(
                name + LORA_A_SUFFIX, _cast_finite(a, np_dtype, name + LORA_A_SUFFIX)
            )
            writer.add_tensor(
                name + LORA_B_SUFFIX, _cast_finite(b, np_dtype, name + LORA_B_SUFFIX)
            )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        size = part.stat().st_size
        if force:
            part.replace(out)  # the staging name is gone after this
        else:
            try:
                os.link(part, out)
            except FileExistsError:
                raise FileExistsError(f"{out} exists, use force to overwrite") from None
    except BaseException:
        try:
            if writer is not None:
                writer.close()
        finally:
            part.unlink(missing_ok=True)
        raise
    if not force:
        # ``out`` is published; a failure to drop the staging name cannot undo that.
        _discard_stage(part)
    return size
