"""Tests for the known upstream edit files and architecture statuses."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from ablit_lora.known import (
    KNOWN_ARCHS,
    KNOWN_FILES,
    KnownFile,
    known_file,
)

FIXTURES = Path(__file__).parent / "fixtures"

FIXTURE_FILES = {
    "qwen4-ablit-u16-28.bin": KnownFile(
        model="Qwen4-35B-A3B", arch="qwen4exp", multiplier=1.5
    ),
    "glm53-ablit-u2024.bin": KnownFile(
        model="GLM-5.3 Flash", arch="glm5-next", multiplier=1.6
    ),
    "q27-ablit-huihui.bin": KnownFile(
        model="Qwen3.8-27B", arch="qwen35", multiplier=1.3
    ),
    "inkling2-ablit.bin": KnownFile(
        model="Inkling-2 Mini", arch="inkling2_loop", multiplier=1.0
    ),
    "deepseek41-abliteration-edit.bin": KnownFile(
        model="DeepSeek V4.1 Flash", arch="deepseek41", multiplier=1.0
    ),
}

ARCH_STATUSES = {
    "qwen4exp": "verified",
    "glm5-next": "unverified",
    "qwen35": "verified",
    "inkling2": "unverified",
    "inkling2_loop": "verified",
    "deepseek41": "unverified",
    "gemma2": "unsuitable",
    "gemma3": "unsuitable",
    "gemma3n": "unsuitable",
    "glm4": "unsuitable",
}


def _digest(name: str) -> str:
    """Return the SHA-256 hex digest of a fixture's bytes."""
    return hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest()


@pytest.mark.parametrize(("name", "expected"), FIXTURE_FILES.items())
def test_fixture_resolves(name: str, expected: KnownFile) -> None:
    digest = _digest(name)

    assert KNOWN_FILES[digest] == expected
    assert known_file(digest) == expected


def test_known_files_has_only_the_fixtures() -> None:
    assert set(KNOWN_FILES) == {_digest(name) for name in FIXTURE_FILES}


def test_unknown_hash_returns_none() -> None:
    assert known_file("0" * 64) is None


def test_uppercase_hash_resolves() -> None:
    name = "qwen4-ablit-u16-28.bin"

    assert known_file(_digest(name).upper()) == FIXTURE_FILES[name]


def test_known_archs_keys_and_statuses() -> None:
    assert set(KNOWN_ARCHS) == set(ARCH_STATUSES)
    for arch, status in ARCH_STATUSES.items():
        assert KNOWN_ARCHS[arch].status == status


def test_deepseek41_stems() -> None:
    entry = KNOWN_ARCHS["deepseek41"]

    assert entry.mixer == ("attn_output_b",)
    assert entry.mlp == ("ffn_down_shexp",)


def test_other_archs_use_general_rule() -> None:
    for arch in set(KNOWN_ARCHS) - {"deepseek41"}:
        entry = KNOWN_ARCHS[arch]
        assert entry.mixer is None
        assert entry.mlp is None


def test_unsuitable_entries_have_reason() -> None:
    unsuitable = [
        entry for entry in KNOWN_ARCHS.values() if entry.status == "unsuitable"
    ]

    assert len(unsuitable) == 4
    assert all(entry.reason for entry in unsuitable)
