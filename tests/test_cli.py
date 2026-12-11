"""Tests for the ``ablit-lora`` command-line interface."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import (
    BASE_HIDDEN,
    BASE_LAYERS,
    make_base_gguf,
    make_edit_bytes,
    make_flat_base_gguf,
)

from ablit_lora.cli import main

FIXTURE = Path(__file__).parent / "fixtures" / "qwen4-ablit-u16-28.bin"
FIXTURE_SHA256 = "b217df4b7082dc623b4c879c64c61817e566bd722a7b256515d82c7a47051e08"
RANK = 3
# Layer 0 mixer is off, layer 1 mixer is weak; both MLP sites are active.
SCALES = np.array([[0.0, 0.5], [0.25, 1.0]], dtype=np.float32)
BAD_MAGIC = b"TFQ27AK2"


def _write_edit(tmp: Path, scales: np.ndarray = SCALES) -> Path:
    path = tmp / "edit.bin"
    path.write_bytes(make_edit_bytes(BASE_HIDDEN, BASE_LAYERS, RANK, scales))
    return path


def _convert_argv(edit: Path, base: Path, out: Path, *extra: str) -> list[str]:
    return [
        "convert",
        "--edit",
        str(edit),
        "--base",
        str(base),
        "--out",
        str(out),
        *extra,
    ]


def test_inspect_fixture(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["inspect", "--edit", str(FIXTURE)]) == 0

    out = capsys.readouterr().out
    assert "rank 8" in out
    assert "active sites 80/80" in out
    assert FIXTURE_SHA256 in out


def test_inspect_reports_site_scale_ranges(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    edit = _write_edit(tmp_path)

    assert main(["inspect", "--edit", str(edit)]) == 0

    out = capsys.readouterr().out
    assert "mixer scale min 0.0000 max 0.2500" in out
    assert "mlp scale min 0.5000 max 1.0000" in out


def test_convert_ok(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    edit = _write_edit(tmp_path)
    base = make_base_gguf(tmp_path)
    out = tmp_path / "adapter.gguf"

    assert main(_convert_argv(edit, base, out)) == 0

    assert out.exists()
    stdout = capsys.readouterr().out
    assert "5 pairs" in stdout
    assert "3 active sites" in stdout
    assert "MiB" in stdout


def test_out_exists_needs_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    edit = _write_edit(tmp_path)
    base = make_base_gguf(tmp_path)
    out = tmp_path / "adapter.gguf"
    out.write_bytes(b"keep me")

    assert main(_convert_argv(edit, base, out)) == 1
    assert out.read_bytes() == b"keep me"
    assert "--force" in capsys.readouterr().err

    assert main(_convert_argv(edit, base, out, "--force")) == 0
    assert out.read_bytes() != b"keep me"


@pytest.mark.parametrize("command", ["inspect", "convert"])
def test_bad_edit_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    edit = tmp_path / "bad.bin"
    edit.write_bytes(BAD_MAGIC + b"\x00" * 12)
    base = make_base_gguf(tmp_path)
    out = tmp_path / "adapter.gguf"
    argv = [command, "--edit", str(edit)]
    if command == "convert":
        argv += ["--base", str(base), "--out", str(out)]

    assert main(argv) == 1

    captured = capsys.readouterr()
    assert captured.err
    assert "Traceback" not in captured.err
    assert not out.exists()


def test_missing_edit_file_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "nope.bin"

    assert main(["inspect", "--edit", str(missing)]) == 1

    err = capsys.readouterr().err
    assert "nope.bin" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("argv", [[], ["convert"], ["inspect"]])
def test_missing_args_exit_2(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(argv)

    assert excinfo.value.code == 2


def test_unsupported_dequantization_is_concise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise NotImplementedError("Dequantization for IQ1_M is not yet implemented")

    monkeypatch.setattr("ablit_lora.cli.convert", boom)
    code = main(
        ["convert", "--edit", "e", "--base", "b", "--out", str(tmp_path / "o.gguf")]
    )
    assert code == 1
    assert "IQ1_M" in capsys.readouterr().err


def test_convert_summary_has_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    edit = _write_edit(tmp_path)
    base = make_base_gguf(tmp_path)

    assert main(_convert_argv(edit, base, tmp_path / "adapter.gguf")) == 0

    captured = capsys.readouterr()
    assert ", status verified" in captured.out
    assert "recommended scale" not in captured.out
    assert "notice:" not in captured.err


def test_convert_unknown_arch_notice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    edit = _write_edit(tmp_path)
    base = make_base_gguf(tmp_path, arch="llama")

    code = main(_convert_argv(edit, base, tmp_path / "adapter.gguf"))

    captured = capsys.readouterr()
    assert code == 0
    assert "notice: unverified architecture llama" in captured.err
    assert ", status unverified" in captured.out


def test_convert_unsuitable_needs_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    edit = _write_edit(tmp_path)
    base = make_base_gguf(tmp_path, arch="gemma2")
    out = tmp_path / "adapter.gguf"

    assert main(_convert_argv(edit, base, out, "--force")) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:")
    assert "unsuitable" in err
    assert not out.exists()
    assert not list(tmp_path.glob("*.part"))

    code = main(_convert_argv(edit, base, out, "--allow-approximate"))
    captured = capsys.readouterr()
    assert code == 0
    assert out.exists()
    assert "notice: approximate adapter" in captured.err
    assert ", status unsuitable" in captured.out


def test_convert_known_file_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = make_flat_base_gguf(tmp_path, "qwen4exp", 2048, 40)

    assert main(_convert_argv(FIXTURE, base, tmp_path / "adapter.gguf")) == 0

    out = capsys.readouterr().out
    assert ", status verified, recommended scale 1.5" in out


def test_convert_nextn_mismatch_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    edit = _write_edit(tmp_path)
    base = make_base_gguf(tmp_path, layers=BASE_LAYERS + 1)

    assert main(_convert_argv(edit, base, tmp_path / "adapter.gguf")) == 1

    err = capsys.readouterr().err
    assert "nextn" in err
    assert "Traceback" not in err


INSPECT_FIXTURES = {
    "qwen4-ablit-u16-28.bin": ("Qwen4-35B-A3B", "1.5"),
    "glm53-ablit-u2024.bin": ("GLM-5.3 Flash", "1.6"),
    "q27-ablit-huihui.bin": ("Qwen3.8-27B", "1.3"),
    "inkling2-ablit.bin": ("Inkling-2 Mini", "1"),
    "deepseek41-abliteration-edit.bin": ("DeepSeek V4.1 Flash", "1"),
}


@pytest.mark.parametrize("name", sorted(INSPECT_FIXTURES))
def test_inspect_formats(name: str, capsys: pytest.CaptureFixture[str]) -> None:
    path = Path(__file__).parent / "fixtures" / name
    magic = path.read_bytes()[:8].decode("ascii")
    model, multiplier = INSPECT_FIXTURES[name]

    assert main(["inspect", "--edit", str(path)]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert f"magic {magic}" in lines
    assert f"upstream {model}, recommended scale {multiplier}" in lines


def test_inspect_unknown_file_has_no_upstream_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    edit = _write_edit(tmp_path)

    assert main(["inspect", "--edit", str(edit)]) == 0

    assert "upstream" not in capsys.readouterr().out


def test_malformed_base_header_is_concise(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    edit = _write_edit(tmp_path)
    base = tmp_path / "broken.gguf"
    base.write_bytes(b"GGUF")

    assert main(_convert_argv(edit, base, tmp_path / "adapter.gguf")) == 1

    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert "broken.gguf" in err
    assert "Traceback" not in err


def test_one_dimensional_target_weight_is_concise(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    edit = _write_edit(tmp_path)
    base = make_base_gguf(
        tmp_path,
        extra_tensors={"blk.1.attn_output.weight": np.zeros(8, dtype=np.float32)},
    )
    out = tmp_path / "adapter.gguf"

    assert main(_convert_argv(edit, base, out)) == 1

    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert "blk.1.attn_output.weight" in err
    assert "Traceback" not in err
    assert not out.exists()
    assert not list(tmp_path.glob("*.part"))


class _ClosedPipe:
    """A stdout whose reader went away, as ``ablit-lora ... | head -0`` leaves it."""

    def write(self, text: str) -> int:
        raise BrokenPipeError

    def flush(self) -> None:
        raise BrokenPipeError

    def fileno(self) -> int:
        raise io.UnsupportedOperation("fileno")


@pytest.mark.parametrize("force", [False, True])
def test_broken_stdout_does_not_fail_a_published_conversion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    force: bool,
) -> None:
    edit = _write_edit(tmp_path)
    base = make_base_gguf(tmp_path)
    out = tmp_path / "adapter.gguf"
    if force:
        out.write_bytes(b"previous adapter")
    monkeypatch.setattr(sys, "stdout", _ClosedPipe())

    argv = _convert_argv(edit, base, out, *(["--force"] if force else []))
    code = main(argv)

    monkeypatch.undo()
    assert code == 0
    assert out.read_bytes()[:4] == b"GGUF"
    assert "warning" in capsys.readouterr().err


def test_inspect_single_site_format(capsys: pytest.CaptureFixture[str]) -> None:
    path = Path(__file__).parent / "fixtures" / "inkling2-ablit.bin"

    assert main(["inspect", "--edit", str(path)]) == 0

    out = capsys.readouterr().out
    assert "active sites 20/24" in out
    assert "mixer scale min" in out
    assert "mlp scale" not in out
    assert "no MLP site" in out


def test_closed_stdout_and_stderr_do_not_change_exit_status(tmp_path: Path) -> None:
    import os
    import subprocess

    edit = _write_edit(tmp_path)
    base = make_base_gguf(tmp_path)
    out = tmp_path / "adapter.gguf"
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "ablit_lora.cli", *_convert_argv(edit, base, out)],
            stdout=write_end,
            stderr=write_end,
            cwd=Path(__file__).parent.parent,
            check=False,
        )
    finally:
        os.close(write_end)

    assert proc.returncode == 0
    assert out.read_bytes()[:4] == b"GGUF"


def _run_with_one_closed_stream(tmp_path: Path, closed: str) -> tuple[int, str, str]:
    """Run ``convert`` with stdout or stderr on a closed pipe, the other captured."""
    import os
    import subprocess

    edit = _write_edit(tmp_path)
    # glm5-next is unverified, so the conversion prints a notice
    base = make_base_gguf(tmp_path, arch="glm5-next")
    out = tmp_path / "adapter.gguf"
    read_end, write_end = os.pipe()
    os.close(read_end)
    streams = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    streams[closed] = write_end
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "ablit_lora.cli", *_convert_argv(edit, base, out)],
            cwd=Path(__file__).parent.parent,
            check=False,
            text=True,
            **streams,
        )
    finally:
        os.close(write_end)
    assert out.read_bytes()[:4] == b"GGUF"
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def test_closed_stderr_leaves_stdout_summary_intact(tmp_path: Path) -> None:
    code, stdout, _ = _run_with_one_closed_stream(tmp_path, "stderr")

    assert code == 0
    assert stdout.startswith("wrote ")


def test_closed_stdout_still_warns_on_stderr(tmp_path: Path) -> None:
    code, _, stderr = _run_with_one_closed_stream(tmp_path, "stdout")

    assert code == 0
    assert "notice:" in stderr
    assert "warning" in stderr
