"""Build a LoRA GGUF adapter from an abliteration edit file and a base GGUF."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal

import numpy as np

from ablit_lora.arch import WEIGHT_SUFFIX, Target, resolve
from ablit_lora.edit import AblitEdit, load_edit
from ablit_lora.gguf_io import BaseModel, open_base, shard_paths, write_adapter
from ablit_lora.known import KnownFile, Status, known_file
from ablit_lora.lora import lora_pair

SCALE_NOTE_KNOWN = (
    "LoRA scale = abliteration multiplier (upstream deployment: {multiplier}); "
    "0 disables"
)
SCALE_NOTE_UNKNOWN = (
    "LoRA scale = abliteration multiplier; start at 1.0 and measure; 0 disables"
)
BIAS_SUFFIX = ".bias"
BIAS_TOLERANCE = 1e-6
MAX_LISTED_BIASES = 3
PACKAGE_NAME = "ablit-lora"
UNKNOWN_VERSION = "unknown"


@dataclass(frozen=True)
class ConvertReport:
    """Summary of a finished conversion."""

    pairs: int
    active_sites: int
    bytes: int
    seconds: float
    status: Status
    notices: list[str]
    multiplier: float | None


def format_multiplier(multiplier: float) -> str:
    """Format an abliteration multiplier compactly: 1.5 -> ``1.5``, 1.0 -> ``1``."""
    return f"{multiplier:g}"


def _converter_version() -> str:
    try:
        return version(PACKAGE_NAME)
    except PackageNotFoundError:
        return UNKNOWN_VERSION


def _check_compatible(edit: AblitEdit, base: BaseModel) -> None:
    if edit.hidden != base.hidden:
        raise ValueError(
            f"edit hidden size {edit.hidden} != base embedding length {base.hidden}"
        )
    if base.layers not in (edit.layers, edit.layers + base.nextn_layers):
        raise ValueError(
            f"edit layers {edit.layers} != base block count {base.layers} "
            f"(base nextn_predict_layers {base.nextn_layers})"
        )


def _biased_tensors(
    base: BaseModel, edit: AblitEdit, targets: list[Target]
) -> list[str]:
    """Return the biases of target projections that the edit would change.

    A LoRA has no bias term, so ``W x + b`` becomes ``(W + BA) x + b`` while the
    edit wants ``(I - s QᵀQ)(W x + b)``: the two differ by ``-s QᵀQ b``.
    """
    found: list[str] = []
    for target in targets:
        name = target.tensor.removesuffix(WEIGHT_SUFFIX) + BIAS_SUFFIX
        if name not in base.names:
            continue
        bias = base.load(name).astype(np.float64)
        weight_shape = base.shape(target.tensor)
        expected = (*weight_shape[:-2], weight_shape[-2])
        if bias.shape != expected or bias.shape[-1] != edit.hidden:
            raise ValueError(
                f"{name}: shape {bias.shape} does not fit weight {target.tensor} "
                f"of shape {weight_shape} (want {expected}, hidden size {edit.hidden})"
            )
        if not np.all(np.isfinite(bias)):
            raise ValueError(f"{name}: bias has non-finite values")
        in_subspace = np.linalg.norm(bias @ edit.basis.astype(np.float64).T, axis=-1)
        if np.any(in_subspace > BIAS_TOLERANCE * np.linalg.norm(bias, axis=-1)):
            found.append(name)
    return found


def _bias_notice(biased: list[str]) -> str:
    listed = ", ".join(biased[:MAX_LISTED_BIASES])
    more = len(biased) - MAX_LISTED_BIASES
    suffix = f" and {more} more" if more > 0 else ""
    return (
        f"approximate adapter: {len(biased)} output projection biases have a "
        f"component in the edited subspace ({listed}{suffix}); a LoRA has no bias term"
    )


def _other_arch_notice(known: KnownFile | None, base_arch: str) -> list[str]:
    if known is None or known.arch == base_arch:
        return []
    return [
        f"edit file published for {known.model} ({known.arch}), base is {base_arch}"
    ]


def _compute_pairs(
    base: BaseModel, edit: AblitEdit, targets: list[Target]
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield one pair at a time so only one dequantized weight is alive."""
    for target in targets:
        try:
            a, b = lora_pair(base.load(target.tensor), edit.basis, target.scale)
        except ValueError as exc:
            raise ValueError(f"{target.tensor}: {exc}") from exc
        yield target.tensor, a, b


def _same_file(a: Path, b: Path) -> bool:
    if a.resolve() == b.resolve():
        return True
    return a.exists() and b.exists() and os.path.samefile(a, b)


def convert(
    edit_path: Path,
    base_path: Path,
    out_path: Path,
    dtype: Literal["f16", "f32"] = "f16",
    force: bool = False,
    allow_approximate: bool = False,
) -> ConvertReport:
    """Convert an edit file and its base GGUF into a LoRA adapter GGUF.

    Raises:
        EditError: The edit file is invalid.
        ValueError: The base model does not match the edit or is unsupported,
            or its architecture is unsuitable, or an edited projection has a
            bias the adapter cannot reproduce, and ``allow_approximate`` is
            false.
    """
    started = time.perf_counter()
    for source in (Path(edit_path), *shard_paths(Path(base_path))):
        if _same_file(Path(out_path), source):
            raise ValueError(
                f"{out_path} is an input file ({source.name}); refusing to overwrite it"
            )
    edit, sha = load_edit(edit_path)
    base = open_base(base_path)
    _check_compatible(edit, base)
    plan = resolve(base.arch, base.names, edit, allow_approximate=allow_approximate)
    known = known_file(sha)
    notices = [*plan.notices, *_other_arch_notice(known, base.arch)]
    biased = _biased_tensors(base, edit, plan.targets)
    if biased:
        notice = _bias_notice(biased)
        if not allow_approximate:
            raise ValueError(f"{notice}; pass --allow-approximate to convert anyway")
        notices.append(notice)
    meta: dict[str, str | float] = {
        "ablit.edit.sha256": sha,
        "ablit.base.file": shard_paths(Path(base_path))[0].name,
        "ablit.converter.version": _converter_version(),
        "ablit.edit.format": edit.fmt,
        "ablit.arch.status": plan.status,
        "ablit.scale.note": SCALE_NOTE_UNKNOWN,
    }
    if known is not None:
        meta["ablit.multiplier.recommended"] = known.multiplier
        meta["ablit.scale.note"] = SCALE_NOTE_KNOWN.format(
            multiplier=format_multiplier(known.multiplier)
        )
    size = write_adapter(
        Path(out_path),
        base.arch,
        edit.rank,
        _compute_pairs(base, edit, plan.targets),
        meta,
        dtype,
        force,
    )
    return ConvertReport(
        pairs=len(plan.targets),
        active_sites=edit.active_sites(),
        bytes=size,
        seconds=time.perf_counter() - started,
        status=plan.status,
        notices=notices,
        multiplier=known.multiplier if known else None,
    )
