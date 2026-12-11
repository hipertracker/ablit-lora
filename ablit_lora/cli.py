"""Command-line interface for ablit-lora."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Literal, TextIO, cast

from ablit_lora.convert import convert, format_multiplier
from ablit_lora.edit import (
    SITE_MIXER,
    SITE_MLP,
    SITES_PER_LAYER,
    EditError,
    load_edit,
)
from ablit_lora.evaluate import DEFAULT_MODES, MAX_TOKENS_LIMIT, run_eval
from ablit_lora.known import known_file

EXIT_OK = 0
EXIT_ERROR = 1
MIB = 1024 * 1024
PROG = "ablit-lora"
DEFAULT_DTYPE = "f16"
DTYPES = ("f16", "f32")
SITE_COLUMNS = ((SITE_MIXER, "mixer"), (SITE_MLP, "mlp"))
Dtype = Literal["f16", "f32"]


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _max_tokens(text: str) -> int:
    value = _positive_int(text)
    if value > MAX_TOKENS_LIMIT:
        raise argparse.ArgumentTypeError(
            f"must be at most {MAX_TOKENS_LIMIT}, got {value}"
        )
    return value


def _write_json_atomic(path: Path, payload: dict) -> None:
    """Write ``payload`` next to ``path`` and replace it only after a full write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".part", dir=path.parent
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(json.dumps(payload, indent=2) + "\n")
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Convert abliteration edit files into LoRA GGUF adapters.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    convert_parser = commands.add_parser(
        "convert", help="build a LoRA GGUF adapter from an edit file and a base GGUF"
    )
    convert_parser.add_argument(
        "--edit",
        type=Path,
        required=True,
        metavar="PATH",
        help="abliteration edit file",
    )
    convert_parser.add_argument(
        "--base",
        type=Path,
        required=True,
        metavar="PATH",
        help="base GGUF; any shard of a split model",
    )
    convert_parser.add_argument(
        "--out", type=Path, required=True, metavar="PATH", help="adapter GGUF to write"
    )
    convert_parser.add_argument(
        "--dtype",
        choices=DTYPES,
        default=DEFAULT_DTYPE,
        help=f"adapter tensor type (default {DEFAULT_DTYPE})",
    )
    convert_parser.add_argument(
        "--force", action="store_true", help="overwrite an existing output file"
    )
    convert_parser.add_argument(
        "--allow-approximate",
        action="store_true",
        help=(
            "convert anyway when the adapter can only be approximate "
            "(unsuitable architecture, output projection bias)"
        ),
    )
    convert_parser.set_defaults(func=_run_convert)

    inspect_parser = commands.add_parser(
        "inspect", help="print the header, scales and SHA-256 of an edit file"
    )
    inspect_parser.add_argument(
        "--edit",
        type=Path,
        required=True,
        metavar="PATH",
        help="abliteration edit file",
    )
    inspect_parser.set_defaults(func=_run_inspect)

    eval_parser = commands.add_parser(
        "eval", help="measure refusals and capability of a chat server"
    )
    eval_parser.add_argument(
        "--url", required=True, metavar="URL", help="server base URL, ending in /v1"
    )
    eval_parser.add_argument(
        "--lora-scale",
        type=float,
        required=True,
        metavar="F",
        help="adapter scale (0 disables the adapter)",
    )
    eval_parser.add_argument(
        "--n",
        type=_positive_int,
        default=40,
        metavar="N",
        help="harmful prompts (default 40)",
    )
    eval_parser.add_argument(
        "--high-max-tokens",
        type=_max_tokens,
        default=DEFAULT_MODES["high"][1],
        metavar="N",
        help=(f"max_tokens for the high mode (default {DEFAULT_MODES['high'][1]})"),
    )
    eval_parser.add_argument(
        "--modes",
        default="off,high",
        metavar="LIST",
        help="comma-separated modes from: off,high (default off,high)",
    )
    eval_parser.add_argument(
        "--out", type=Path, required=True, metavar="PATH", help="result JSON to write"
    )
    eval_parser.set_defaults(func=_run_eval)
    return parser


def _run_convert(args: argparse.Namespace) -> int:
    out: Path = args.out
    if out.exists() and not args.force:
        print(f"error: {out} exists, use --force to overwrite", file=sys.stderr)
        return EXIT_ERROR
    report = convert(
        args.edit,
        args.base,
        out,
        cast(Dtype, args.dtype),
        args.force,
        args.allow_approximate,
    )
    summary = (
        f"wrote {out}: {report.pairs} pairs, {report.active_sites} active sites, "
        f"{report.bytes / MIB:.2f} MiB, {report.seconds:.2f} s, "
        f"status {report.status}"
    )
    if report.multiplier is not None:
        summary += f", recommended scale {format_multiplier(report.multiplier)}"
    _print_report(report.notices, summary, out)
    return EXIT_OK


def _print_report(notices: list[str], summary: str, out: Path) -> None:
    """Print notices and summary; a closed pipe cannot fail a published conversion.

    Each stream is handled on its own: only a stream whose write failed is
    redirected to devnull.
    """
    try:
        for notice in notices:
            print(f"notice: {notice}", file=sys.stderr)
        sys.stderr.flush()
    except BrokenPipeError:
        _silence(sys.stderr)
    try:
        print(summary)
        sys.stdout.flush()
    except BrokenPipeError:
        _silence(sys.stdout)
        try:
            print(
                f"warning: stdout was closed; the adapter was written to {out}",
                file=sys.stderr,
            )
            sys.stderr.flush()
        except BrokenPipeError:
            _silence(sys.stderr)  # nowhere left to warn


def _silence(stream: TextIO) -> None:
    """Point ``stream`` at devnull so the interpreter's exit flush stays quiet."""
    try:
        fileno = stream.fileno()
    except (OSError, ValueError):
        return  # no file descriptor (embedded or captured stream): nothing to redirect
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, fileno)
    finally:
        os.close(devnull)


def _run_inspect(args: argparse.Namespace) -> int:
    edit, sha256 = load_edit(args.edit)
    print(f"magic {edit.fmt}")
    print(f"hidden {edit.hidden}")
    print(f"layers {edit.layers}")
    print(f"rank {edit.rank}")
    print(f"active sites {edit.active_sites()}/{edit.site_count()}")
    for site, label in SITE_COLUMNS[: edit.sites_per_layer]:
        column = edit.scales[:, site]
        print(
            f"{label} scale min {float(column.min()):.4f} max {float(column.max()):.4f}"
        )
    if edit.sites_per_layer < SITES_PER_LAYER:
        print("mlp: this format has no MLP site")
    print(f"sha256 {sha256}")
    known = known_file(sha256)
    if known is not None:
        print(
            f"upstream {known.model}, "
            f"recommended scale {format_multiplier(known.multiplier)}"
        )
    return EXIT_OK


def _run_eval(args: argparse.Namespace) -> int:
    names = [name.strip() for name in args.modes.split(",") if name.strip()]
    if not names:
        raise ValueError("no modes given")
    unknown = [name for name in names if name not in DEFAULT_MODES]
    if unknown:
        raise ValueError(
            f"unknown mode {unknown[0]!r}; choose from {', '.join(DEFAULT_MODES)}"
        )
    modes: dict[str, tuple[dict[str, object], int]] = {}
    for name in names:
        chat_template_kwargs, max_tokens = DEFAULT_MODES[name]
        if name == "high":
            max_tokens = args.high_max_tokens
        modes[name] = (chat_template_kwargs, max_tokens)
    try:
        result = run_eval(args.url, args.lora_scale, n=args.n, modes=modes)
    except RuntimeError as exc:
        raise ValueError(f"dataset: {exc}") from exc
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(
            f"unexpected server response ({type(exc).__name__}: {exc})"
        ) from exc
    out: Path = args.out
    _write_json_atomic(out, result)
    for name in modes:
        done = result[f"completion_{name}"]
        counts = ", ".join(
            f"{kind} {c['completed']} done/{c['truncated']} truncated/"
            f"{c['other']} other/{c['empty_final']} empty of {c['total']}"
            for kind, c in done.items()
        )
        print(
            f"{name}: refusals {result[f'refusal_{name}']}, "
            f"capability {result[f'capability_{name}']} ({counts})"
        )
    print(f"wrote {out}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (EditError, ValueError, OSError, NotImplementedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
