"""End-to-end tests of ``convert`` on synthetic base GGUF files."""

from __future__ import annotations

import sys
from pathlib import Path

import gguf
import numpy as np
import pytest

from conftest import (
    BASE_HIDDEN,
    SEED,
    make_base_gguf,
    make_edit_bytes,
    make_flat_base_gguf,
)

from ablit_lora.arch import resolve
from ablit_lora.convert import convert
from ablit_lora.edit import AblitEdit, load_edit
from ablit_lora.gguf_io import open_base, shard_paths
from ablit_lora.lora import lora_pair

FIXTURES = Path(__file__).parent / "fixtures"

RANK = 3
# Layer 0 mixer (ssm_out) is switched off; the other three sites are active.
SCALES = np.array([[0.0, 0.7], [0.5, 1.0]], dtype=np.float32)


def _write_edit(tmp: Path, hidden: int = BASE_HIDDEN, layers: int = 2) -> Path:
    scales = np.resize(SCALES, (layers, 2))
    path = tmp / "edit.bin"
    path.write_bytes(make_edit_bytes(hidden, layers, RANK, scales))
    return path


def _field_str(reader: gguf.GGUFReader, key: str) -> str:
    field = reader.fields[key]
    return bytes(field.parts[field.data[0]]).decode()


def _field_num(reader: gguf.GGUFReader, key: str) -> float:
    field = reader.fields[key]
    return float(field.parts[field.data[0]][0])


def _tensors(path: Path) -> dict[str, gguf.ReaderTensor]:
    return {t.name: t for t in gguf.GGUFReader(str(path)).tensors}


@pytest.fixture
def edit_path(tmp_path: Path) -> Path:
    return _write_edit(tmp_path)


@pytest.fixture
def base_path(tmp_path: Path) -> Path:
    return make_base_gguf(tmp_path)


def test_adapter_metadata(tmp_path: Path, edit_path: Path, base_path: Path) -> None:
    out = tmp_path / "out.gguf"
    _, sha = load_edit(edit_path)
    convert(edit_path, base_path, out)
    reader = gguf.GGUFReader(str(out))
    assert _field_str(reader, "general.type") == "adapter"
    assert _field_str(reader, "adapter.type") == "lora"
    assert _field_num(reader, "adapter.lora.alpha") == RANK
    assert _field_str(reader, "general.architecture") == "qwen4exp"
    assert _field_str(reader, "ablit.edit.sha256") == sha
    assert _field_str(reader, "ablit.base.file") == base_path.name
    assert "ablit.converter.version" in reader.fields
    assert _field_str(reader, "ablit.scale.note") == (
        "LoRA scale = abliteration multiplier; start at 1.0 and measure; 0 disables"
    )


def test_adapter_shapes(tmp_path: Path, edit_path: Path, base_path: Path) -> None:
    out = tmp_path / "out.gguf"
    report = convert(edit_path, base_path, out)
    tensors = _tensors(out)
    name = "blk.1.attn_output.weight"
    assert list(tensors[f"{name}.lora_a"].shape) == [128, RANK]
    assert list(tensors[f"{name}.lora_b"].shape) == [RANK, 64]
    name = "blk.0.ffn_down_exps.weight"
    assert list(tensors[f"{name}.lora_a"].shape) == [32, RANK, 4]
    assert list(tensors[f"{name}.lora_b"].shape) == [RANK, 64, 4]
    assert not any(n.startswith("blk.0.ssm_out") for n in tensors)
    assert report.pairs == 5
    assert report.active_sites == 3
    assert report.pairs * 2 == len(tensors)
    assert report.bytes == out.stat().st_size


def _check_equivalence(
    edit: AblitEdit, base_path: Path, out: Path, tolerance: float
) -> None:
    base = open_base(base_path)
    tensors = _tensors(out)
    rng = np.random.default_rng(SEED + 2)
    for target in resolve(base.arch, base.names, edit).targets:
        weight = base.load(target.tensor)
        a = tensors[f"{target.tensor}.lora_a"].data.astype(np.float32)
        b = tensors[f"{target.tensor}.lora_b"].data.astype(np.float32)
        x = rng.standard_normal(weight.shape[-1]).astype(np.float32)
        if weight.ndim == 2:
            y = weight @ x
            got = y + b @ (a @ x)
        else:
            y = np.einsum("eoi,i->eo", weight, x)
            got = y + np.einsum("eor,er->eo", b, np.einsum("eri,i->er", a, x))
        q = edit.basis
        want = y - target.scale * (y @ q.T) @ q
        assert np.max(np.abs(got - want)) <= tolerance * np.max(np.abs(y))


@pytest.mark.parametrize(("dtype", "tolerance"), [("f32", 1e-5), ("f16", 2e-3)])
def test_adapter_equivalence(
    tmp_path: Path, edit_path: Path, base_path: Path, dtype: str, tolerance: float
) -> None:
    out = tmp_path / "out.gguf"
    convert(edit_path, base_path, out, dtype=dtype)  # type: ignore[arg-type]
    edit, _ = load_edit(edit_path)
    _check_equivalence(edit, base_path, out, tolerance)


def test_shard_paths_lists_siblings(tmp_path: Path) -> None:
    first = make_base_gguf(tmp_path, split=True)
    paths = shard_paths(first)
    assert [p.name for p in paths] == [
        "base-00001-of-00002.gguf",
        "base-00002-of-00002.gguf",
    ]
    assert shard_paths(paths[1]) == paths
    single = tmp_path / "plain.gguf"
    assert shard_paths(single) == [single]


def test_shard_paths_missing_sibling(tmp_path: Path) -> None:
    first = make_base_gguf(tmp_path, split=True)
    (tmp_path / "base-00002-of-00002.gguf").unlink()
    with pytest.raises(ValueError, match="00002"):
        shard_paths(first)


def test_shards_from_any_shard(tmp_path: Path, edit_path: Path) -> None:
    single = make_base_gguf(tmp_path, name="single")
    first = make_base_gguf(tmp_path, split=True)
    second = first.with_name("base-00002-of-00002.gguf")
    out_single = tmp_path / "single_out.gguf"
    out_split = tmp_path / "split_out.gguf"
    convert(edit_path, single, out_single)
    convert(edit_path, second, out_split)
    a, b = _tensors(out_single), _tensors(out_split)
    assert a.keys() == b.keys()
    for name in a:
        assert np.array_equal(a[name].data, b[name].data)
    reader = gguf.GGUFReader(str(out_split))
    assert _field_str(reader, "ablit.base.file") == first.name


@pytest.mark.parametrize("case", ["hidden", "layers", "arch"])
def test_mismatch_leaves_no_file(tmp_path: Path, case: str) -> None:
    edit_path = _write_edit(
        tmp_path,
        hidden=32 if case == "hidden" else BASE_HIDDEN,
        layers=3 if case == "layers" else 2,
    )
    base = make_base_gguf(tmp_path, arch="gemma2" if case == "arch" else "qwen4exp")
    out = tmp_path / "out.gguf"
    with pytest.raises(ValueError):
        convert(edit_path, base, out)
    assert not out.exists()
    assert not list(tmp_path.glob("*.part"))


def test_failure_during_compute_cleans_part_file(
    tmp_path: Path, edit_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = make_base_gguf(tmp_path)
    out = tmp_path / "out.gguf"
    calls = {"n": 0}
    import ablit_lora.convert as module

    real = module.lora_pair

    def flaky(*args, **kwargs):  # noqa: ANN002, ANN003
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("boom")
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "lora_pair", flaky)
    with pytest.raises(RuntimeError, match="boom"):
        convert(edit_path, base, out)
    assert not out.exists()
    assert not list(tmp_path.glob("*.part"))


def test_failure_after_header_with_failing_close_cleans_part_file(
    tmp_path: Path, edit_path: Path, base_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out.gguf"
    seen = {"part_existed": False}
    real_close = gguf.GGUFWriter.close

    def failing_write(self: gguf.GGUFWriter) -> None:
        seen["part_existed"] = bool(list(tmp_path.glob("*.part")))
        raise OSError("disk full")

    def failing_close(self: gguf.GGUFWriter) -> None:
        real_close(self)
        raise OSError("close failed")

    monkeypatch.setattr(gguf.GGUFWriter, "write_tensors_to_file", failing_write)
    monkeypatch.setattr(gguf.GGUFWriter, "close", failing_close)
    with pytest.raises(OSError):
        convert(edit_path, base_path, out)
    assert seen["part_existed"]
    assert not out.exists()
    assert not list(tmp_path.glob("*.part"))


def test_failed_conversion_preserves_existing_part(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    from ablit_lora.gguf_io import write_adapter

    out = tmp_path / "adapter.gguf"
    part = tmp_path / "adapter.gguf.part"
    part.write_bytes(b"other writer")
    pairs = MagicMock()
    pairs.__iter__.side_effect = ValueError("bad weight")

    with pytest.raises(ValueError, match="bad weight"):
        write_adapter(out, "qwen4exp", 8, pairs, {}, "f16")

    assert part.read_bytes() == b"other writer"
    assert not out.exists()


def test_existing_out_is_not_replaced_without_force(
    tmp_path: Path, edit_path: Path, base_path: Path
) -> None:
    out = tmp_path / "out.gguf"
    out.write_bytes(b"precious")
    with pytest.raises(FileExistsError, match="--force|force"):
        convert(edit_path, base_path, out)
    assert out.read_bytes() == b"precious"
    assert not list(tmp_path.glob("*.part"))
    convert(edit_path, base_path, out, force=True)
    assert out.read_bytes() != b"precious"
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize("target", ["edit", "base", "alias"])
def test_out_equal_to_input_is_refused_even_with_force(
    tmp_path: Path, edit_path: Path, target: str
) -> None:
    first = make_base_gguf(tmp_path, split=True)
    second = first.with_name("base-00002-of-00002.gguf")
    out = {
        "edit": edit_path,
        "base": second,
        "alias": tmp_path / "." / "sub" / ".." / first.name,
    }[target]
    (tmp_path / "sub").mkdir()
    before = out.read_bytes() if out.exists() else None
    with pytest.raises(ValueError, match="input"):
        convert(edit_path, first, out, force=True)
    assert out.read_bytes() == before
    assert not list(tmp_path.glob("*.part"))


@pytest.mark.parametrize(("dtype", "ggml"), [("f16", "F16"), ("f32", "F32")])
def test_adapter_tensor_type(
    tmp_path: Path, edit_path: Path, base_path: Path, dtype: str, ggml: str
) -> None:
    out = tmp_path / "out.gguf"
    convert(edit_path, base_path, out, dtype=dtype)  # type: ignore[arg-type]
    types = {t.tensor_type.name for t in _tensors(out).values()}
    assert types == {ggml}


def test_shard_paths_rejects_bad_index(tmp_path: Path) -> None:
    for name in ("m-00004-of-00003.gguf", "m-00000-of-00000.gguf"):
        with pytest.raises(ValueError, match="shard"):
            shard_paths(tmp_path / name)


def test_shard_paths_missing_named_shard(tmp_path: Path) -> None:
    make_base_gguf(tmp_path, split=True)
    with pytest.raises(ValueError, match="00001-of-00003"):
        shard_paths(tmp_path / "base-00001-of-00003.gguf")


def test_open_base_rejects_opposite_endian(tmp_path: Path) -> None:
    path = tmp_path / "be.gguf"
    opposite = (
        gguf.GGUFEndian.BIG if sys.byteorder == "little" else gguf.GGUFEndian.LITTLE
    )
    writer = gguf.GGUFWriter(str(path), "qwen4exp", endianess=opposite)
    writer.add_embedding_length(4)
    writer.add_block_count(1)
    writer.add_tensor("w", np.zeros((2, 2), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with pytest.raises(ValueError, match="endian"):
        open_base(path)


def test_writer_constructor_failure_removes_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ablit_lora.gguf_io import write_adapter

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("cannot open")

    monkeypatch.setattr(gguf, "GGUFWriter", boom)
    with pytest.raises(OSError, match="cannot open"):
        write_adapter(tmp_path / "a.gguf", "qwen4exp", 8, [], {}, "f16")
    assert list(tmp_path.iterdir()) == []


def test_out_equal_to_edit_is_refused_before_loading(
    tmp_path: Path, edit_path: Path, base_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ablit_lora.convert as module

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("load_edit entered")

    monkeypatch.setattr(module, "load_edit", forbidden)
    before = edit_path.read_bytes()
    with pytest.raises(ValueError, match="input"):
        convert(edit_path, base_path, edit_path, force=True)
    assert edit_path.read_bytes() == before


def test_convert_qwen4_metadata_compatible(tmp_path: Path) -> None:
    edit_path = FIXTURES / "qwen4-ablit-u16-28.bin"
    edit, sha = load_edit(edit_path)
    base_path = make_flat_base_gguf(tmp_path, "qwen4exp", edit.hidden, edit.layers)
    out = tmp_path / "out.gguf"

    report = convert(edit_path, base_path, out)

    reader = gguf.GGUFReader(str(out))
    assert _field_str(reader, "ablit.scale.note") == (
        "LoRA scale = abliteration multiplier (upstream deployment: 1.5); 0 disables"
    )
    assert _field_str(reader, "ablit.edit.format") == "TFQ27AK1"
    assert _field_str(reader, "ablit.arch.status") == "verified"
    assert _field_num(reader, "ablit.multiplier.recommended") == 1.5
    assert _field_str(reader, "ablit.edit.sha256") == sha
    assert report.status == "verified"
    assert report.multiplier == 1.5
    assert report.notices == []
    base = open_base(base_path)
    tensors = _tensors(out)
    assert report.pairs == len(tensors) // 2 == 80
    for target in resolve(base.arch, base.names, edit).targets:
        a, b = lora_pair(base.load(target.tensor), edit.basis, target.scale)
        assert np.array_equal(
            tensors[f"{target.tensor}.lora_a"].data, a.astype(np.float16)
        )
        assert np.array_equal(
            tensors[f"{target.tensor}.lora_b"].data, b.astype(np.float16)
        )


def test_unknown_file_has_no_recommended_multiplier(
    tmp_path: Path, edit_path: Path, base_path: Path
) -> None:
    out = tmp_path / "out.gguf"

    report = convert(edit_path, base_path, out)

    reader = gguf.GGUFReader(str(out))
    assert "ablit.multiplier.recommended" not in reader.fields
    assert _field_str(reader, "ablit.edit.format") == "TFQ27AK1"
    assert report.multiplier is None


def test_known_file_other_arch_notice(tmp_path: Path) -> None:
    edit_path = FIXTURES / "glm53-ablit-u2024.bin"
    edit, _ = load_edit(edit_path)
    base_path = make_flat_base_gguf(tmp_path, "qwen4exp", edit.hidden, edit.layers)
    out = tmp_path / "out.gguf"

    report = convert(edit_path, base_path, out)

    assert report.notices == [
        "edit file published for GLM-5.3 Flash (glm5-next), base is qwen4exp"
    ]
    assert report.multiplier == 1.6
    reader = gguf.GGUFReader(str(out))
    assert _field_str(reader, "ablit.scale.note") == (
        "LoRA scale = abliteration multiplier (upstream deployment: 1.6); 0 disables"
    )


@pytest.mark.parametrize("with_key", [True, False])
def test_nextn_extra_block(tmp_path: Path, edit_path: Path, with_key: bool) -> None:
    base_path = make_base_gguf(tmp_path, layers=3, nextn=1 if with_key else None)
    out = tmp_path / "out.gguf"

    if with_key:
        report = convert(edit_path, base_path, out)
        assert report.pairs == 5
        assert out.exists()
        return
    with pytest.raises(ValueError) as excinfo:
        convert(edit_path, base_path, out)
    message = str(excinfo.value)
    assert "2" in message and "3" in message and "nextn" in message
    assert not out.exists()


def test_nextn_does_not_excuse_a_wider_gap(tmp_path: Path, edit_path: Path) -> None:
    base_path = make_base_gguf(tmp_path, layers=4, nextn=1)

    with pytest.raises(ValueError, match="nextn"):
        convert(edit_path, base_path, tmp_path / "out.gguf")


def test_unsuitable_arch_needs_allow_approximate(
    tmp_path: Path, edit_path: Path
) -> None:
    base_path = make_base_gguf(tmp_path, arch="gemma2")
    out = tmp_path / "out.gguf"

    with pytest.raises(ValueError, match="unsuitable"):
        convert(edit_path, base_path, out, force=True)
    assert not out.exists()

    report = convert(edit_path, base_path, out, allow_approximate=True)
    assert report.status == "unsuitable"
    assert any(n.startswith("approximate adapter") for n in report.notices)
    assert _field_str(gguf.GGUFReader(str(out)), "ablit.arch.status") == "unsuitable"


def _inkling_edit(tmp: Path, scale: float) -> Path:
    from conftest import make_edit_bytes_for

    path = tmp / "inkling-edit.bin"
    basis = np.eye(1, BASE_HIDDEN, dtype=np.float32)
    scales = np.array([0.0, scale], dtype=np.float32)
    path.write_bytes(make_edit_bytes_for("TFINK2A1", BASE_HIDDEN, 2, 1, scales, basis))
    return path


def test_force_keeps_adapter_when_f16_factor_overflows(tmp_path: Path) -> None:
    from ablit_lora.cli import main

    edit_path = _inkling_edit(tmp_path, 100_000.0)
    base = make_base_gguf(tmp_path, arch="inkling2")
    out = tmp_path / "adapter.gguf"
    out.write_bytes(b"previous adapter")

    code = main(
        [
            "convert",
            "--edit",
            str(edit_path),
            "--base",
            str(base),
            "--out",
            str(out),
            "--force",
        ]
    )

    assert code == 1
    assert out.read_bytes() == b"previous adapter"
    assert not list(tmp_path.glob("*.part"))


def test_f16_overflow_names_tensor_and_suggests_f32(tmp_path: Path) -> None:
    edit_path = _inkling_edit(tmp_path, 100_000.0)
    base = make_base_gguf(tmp_path, arch="inkling2")

    with pytest.raises(ValueError, match=r"blk\.1\.attn_output\.weight.*--dtype f32"):
        convert(edit_path, base, tmp_path / "out.gguf")

    report = convert(edit_path, base, tmp_path / "out32.gguf", dtype="f32")
    assert report.pairs == 1
    tensors = _tensors(tmp_path / "out32.gguf")
    assert float(tensors["blk.1.attn_output.weight.lora_b"].data.min()) == -100_000.0


@pytest.mark.parametrize(
    "nextn,message",
    [("1", "nextn_predict_layers"), (-1, "nextn_predict_layers"), (2, "nextn")],
)
def test_malformed_nextn_is_rejected(
    tmp_path: Path, edit_path: Path, nextn: int | str, message: str
) -> None:
    base = make_base_gguf(tmp_path, nextn=nextn)

    with pytest.raises(ValueError, match=message) as excinfo:
        convert(edit_path, base, tmp_path / "out.gguf")
    assert base.name in str(excinfo.value)
    assert not (tmp_path / "out.gguf").exists()


def _bias_in_subspace() -> np.ndarray:
    """Return a bias equal to the first basis row of the test edit."""
    from conftest import orthonormal_basis

    return orthonormal_basis(RANK, BASE_HIDDEN)[0].copy()


def _bias_orthogonal() -> np.ndarray:
    """Return a bias with no component in the test edit's basis."""
    from conftest import orthonormal_basis

    basis = orthonormal_basis(RANK, BASE_HIDDEN).astype(np.float64)
    vec = np.random.default_rng(SEED).standard_normal(BASE_HIDDEN)
    vec -= basis.T @ (basis @ vec)
    return vec.astype(np.float32)


def test_bias_in_edited_subspace_needs_allow_approximate(
    tmp_path: Path, edit_path: Path
) -> None:
    bias = {"blk.1.attn_output.bias": _bias_in_subspace()}
    base = make_base_gguf(tmp_path, extra_tensors=bias)
    out = tmp_path / "out.gguf"

    with pytest.raises(ValueError, match=r"blk\.1\.attn_output\.bias"):
        convert(edit_path, base, out)
    assert not out.exists()

    report = convert(edit_path, base, out, allow_approximate=True)
    assert any("blk.1.attn_output.bias" in n for n in report.notices)
    assert report.status == "verified"


def test_bias_orthogonal_to_basis_is_exact(tmp_path: Path, edit_path: Path) -> None:
    bias = {"blk.1.attn_output.bias": _bias_orthogonal()}
    base = make_base_gguf(tmp_path, extra_tensors=bias)

    report = convert(edit_path, base, tmp_path / "out.gguf")

    assert report.notices == []


def test_bias_notice_names_at_most_three(tmp_path: Path, edit_path: Path) -> None:
    row = _bias_in_subspace()
    bias = {
        "blk.1.attn_output.bias": row,
        "blk.0.ffn_down_shexp.bias": row,
        "blk.1.ffn_down_shexp.bias": row,
        "blk.0.ffn_down_exps.bias": np.tile(row, (4, 1)),
    }
    base = make_base_gguf(tmp_path, extra_tensors=bias)

    report = convert(edit_path, base, tmp_path / "out.gguf", allow_approximate=True)

    notice = next(n for n in report.notices if ".bias" in n)
    assert notice.count(".bias") == 3


def test_published_adapter_survives_staging_cleanup_failure(
    tmp_path: Path,
    edit_path: Path,
    base_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out.gguf"
    real_unlink = Path.unlink

    def failing_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.suffix == ".part":
            raise OSError("cannot unlink")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", failing_unlink)

    report = convert(edit_path, base_path, out)

    assert report.pairs == 5
    assert gguf.GGUFReader(str(out)).tensors
    assert "warning" in capsys.readouterr().err


def test_forced_replace_leaves_a_recreated_staging_name_alone(
    tmp_path: Path,
    edit_path: Path,
    base_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "out.gguf"
    out.write_bytes(b"previous adapter")
    real_replace = Path.replace
    recreated: list[Path] = []

    def replace_then_reuse_name(self: Path, target: Path) -> Path:
        result = real_replace(self, target)
        if self.suffix == ".part":
            self.write_bytes(b"someone else's file")
            recreated.append(self)
        return result

    monkeypatch.setattr(Path, "replace", replace_then_reuse_name)

    report = convert(edit_path, base_path, out, force=True)

    assert report.pairs == 5
    assert recreated
    assert recreated[0].read_bytes() == b"someone else's file"


def test_field_int_requires_exactly_one_value() -> None:
    from types import SimpleNamespace

    import gguf

    from ablit_lora import gguf_io

    field = SimpleNamespace(types=[gguf.GGUFValueType.UINT32], data=[], parts=[])
    reader = SimpleNamespace(fields={"x.block_count": field})

    with pytest.raises(ValueError, match=r"base\.gguf.*x\.block_count"):
        gguf_io._field_int(reader, "x.block_count", Path("base.gguf"))


def _convert_with_bias(tmp_path: Path, edit_path: Path, name: str, bias, **kwargs):
    base = make_base_gguf(tmp_path, extra_tensors={name: bias})
    return convert(edit_path, base, tmp_path / "out.gguf", **kwargs)


def test_large_finite_bias_requires_opt_in(tmp_path: Path, edit_path: Path) -> None:
    bias = np.zeros(BASE_HIDDEN, dtype=np.float32)
    bias[:] = _bias_in_subspace() * np.float32(1e20)

    with pytest.raises(ValueError, match=r"blk\.1\.attn_output\.bias"):
        _convert_with_bias(tmp_path, edit_path, "blk.1.attn_output.bias", bias)


def test_tiny_aligned_bias_requires_opt_in(tmp_path: Path, edit_path: Path) -> None:
    bias = _bias_in_subspace() * np.float32(1e-25)

    with pytest.raises(ValueError, match=r"blk\.1\.attn_output\.bias"):
        _convert_with_bias(tmp_path, edit_path, "blk.1.attn_output.bias", bias)


def test_expert_bias_is_judged_per_expert(tmp_path: Path, edit_path: Path) -> None:
    bias = np.zeros((4, BASE_HIDDEN), dtype=np.float32)
    bias[0] = _bias_in_subspace()
    bias[1] = _bias_orthogonal() * np.float32(1e7)

    with pytest.raises(ValueError, match=r"blk\.0\.ffn_down_exps\.bias"):
        _convert_with_bias(tmp_path, edit_path, "blk.0.ffn_down_exps.bias", bias)


def test_non_finite_bias_is_rejected(tmp_path: Path, edit_path: Path) -> None:
    bias = _bias_orthogonal()
    bias[3] = np.nan

    with pytest.raises(ValueError, match=r"blk\.1\.attn_output\.bias.*finite"):
        _convert_with_bias(tmp_path, edit_path, "blk.1.attn_output.bias", bias)


def test_scalar_bias_is_rejected(tmp_path: Path, edit_path: Path) -> None:
    bias = np.zeros((), dtype=np.float32)

    with pytest.raises(ValueError, match=r"blk\.1\.attn_output\.bias"):
        _convert_with_bias(tmp_path, edit_path, "blk.1.attn_output.bias", bias)


def test_bias_shape_must_match_weight(tmp_path: Path, edit_path: Path) -> None:
    bias = np.zeros((4, BASE_HIDDEN), dtype=np.float32)  # 2D bias on a 2D weight

    with pytest.raises(ValueError, match=r"blk\.1\.attn_output\.bias"):
        _convert_with_bias(tmp_path, edit_path, "blk.1.attn_output.bias", bias)


def test_truncated_block_count_names_file_and_key(tmp_path: Path) -> None:
    base = tmp_path / "broken.gguf"
    writer = gguf.GGUFWriter(str(base), "qwen4exp")
    writer.add_embedding_length(64)
    writer.add_block_count(2)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()
    base.write_bytes(base.read_bytes()[:-4])

    with pytest.raises(ValueError, match=r"broken\.gguf.*qwen4exp\.block_count"):
        open_base(base)


def test_expert_bias_count_must_match_weight_with_force(
    tmp_path: Path, edit_path: Path
) -> None:
    from ablit_lora.cli import main

    bias = np.zeros((3, BASE_HIDDEN), dtype=np.float32)  # weight has 4 experts
    base = make_base_gguf(tmp_path, extra_tensors={"blk.0.ffn_down_exps.bias": bias})
    out = tmp_path / "out.gguf"
    out.write_bytes(b"previous adapter")

    code = main(
        [
            "convert",
            "--edit",
            str(edit_path),
            "--base",
            str(base),
            "--out",
            str(out),
            "--force",
        ]
    )

    assert code == 1
    assert out.read_bytes() == b"previous adapter"
