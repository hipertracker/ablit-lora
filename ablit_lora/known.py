"""Upstream edit files and architecture support statuses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Status = Literal["verified", "unverified", "unsuitable"]

UNSUITABLE_REASON = (
    "norm after the output projection (post_attention_norm / post_ffw_norm) "
    "before the residual add; a LoRA cannot reproduce the edit exactly"
)


@dataclass(frozen=True)
class KnownFile:
    """An upstream edit file, identified by the SHA-256 of its bytes."""

    model: str
    arch: str
    multiplier: float


KNOWN_FILES: dict[str, KnownFile] = {
    "b217df4b7082dc623b4c879c64c61817e566bd722a7b256515d82c7a47051e08": KnownFile(
        model="Qwen4-35B-A3B", arch="qwen4exp", multiplier=1.5
    ),
    "5890f6fd03cabf06b8b054d323cc6060a86e61ce3387d9c76c348656bda0254a": KnownFile(
        model="GLM-5.3 Flash", arch="glm5-next", multiplier=1.6
    ),
    "e48476ab8d66b59c3e50bbf15175f408e5a560495f293adc33981ee083788ac3": KnownFile(
        model="Qwen3.8-27B", arch="qwen35", multiplier=1.3
    ),
    "6aafe775ee3115113438a2a87c536e0f029995523c836cb904964e4cac9878ed": KnownFile(
        model="Inkling-2 Mini", arch="inkling2_loop", multiplier=1.0
    ),
    "de9da097af31853d1f39c9d131528ecf330751fcec55b7e6a307d560b7a115ed": KnownFile(
        model="DeepSeek V4.1 Flash", arch="deepseek41", multiplier=1.0
    ),
}


def known_file(sha256: str) -> KnownFile | None:
    """Return the known edit file with this SHA-256 digest, if any.

    The digest is matched case-insensitively.
    """
    return KNOWN_FILES.get(sha256.lower())


@dataclass(frozen=True)
class ArchEntry:
    """Support status of one architecture and its LoRA tensor stems.

    ``mixer`` and ``mlp`` are ``None`` when the general rule applies.
    """

    status: Status
    mixer: tuple[str, ...] | None = None
    mlp: tuple[str, ...] | None = None
    reason: str = ""


KNOWN_ARCHS: dict[str, ArchEntry] = {
    "qwen4exp": ArchEntry(status="verified"),
    "glm5-next": ArchEntry(status="unverified"),
    "qwen35": ArchEntry(status="verified"),
    "inkling2": ArchEntry(status="unverified"),
    "inkling2_loop": ArchEntry(status="verified"),
    "deepseek41": ArchEntry(
        status="unverified",
        mixer=("attn_output_b",),
        mlp=("ffn_down_shexp",),
    ),
    "gemma2": ArchEntry(status="unsuitable", reason=UNSUITABLE_REASON),
    "gemma3": ArchEntry(status="unsuitable", reason=UNSUITABLE_REASON),
    "gemma3n": ArchEntry(status="unsuitable", reason=UNSUITABLE_REASON),
    "glm4": ArchEntry(status="unsuitable", reason=UNSUITABLE_REASON),
}
