"""Site resolution: map abliteration sites to output projections of a model."""

from __future__ import annotations

from dataclasses import dataclass

from ablit_lora.edit import SITE_MIXER, SITE_MLP, AblitEdit
from ablit_lora.known import KNOWN_ARCHS, ArchEntry, Status

BLOCK_PREFIX = "blk."
WEIGHT_SUFFIX = ".weight"

DEFAULT_MIXER_STEMS = ("attn_output", "ssm_out")
DEFAULT_MLP_STEMS = ("ffn_down_exps", "ffn_down_shexp", "ffn_down")
# Sites defined by the edit format itself (upstream TFABL001 README): the mixer
# is the final attention projection, the MLP site the shared expert only.
FORMAT_STEMS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "TFABL001": (("attn_output_b",), ("ffn_down_shexp",)),
}
POST_NORM_FRAGMENTS = (
    "post_attention_norm",
    "post_ffw_norm",
    "attn_post_norm",
    "ffn_post_norm",
    "post_norm",
)
MAX_LISTED_POST_NORMS = 3
SITE_NAMES = {SITE_MIXER: "mixer", SITE_MLP: "mlp"}


@dataclass(frozen=True)
class Target:
    """One output projection to abliterate, with its edit site and scale."""

    tensor: str
    layer: int
    site: int
    scale: float


def _matching_stems(
    tensor_names: set[str], layer: int, stems: tuple[str, ...]
) -> list[str]:
    """Return the stems whose tensor exists in ``layer``, in ``stems`` order."""
    prefix = f"{BLOCK_PREFIX}{layer}."
    return [stem for stem in stems if f"{prefix}{stem}{WEIGHT_SUFFIX}" in tensor_names]


@dataclass(frozen=True)
class Plan:
    """Resolved conversion plan: targets, support status and user notices."""

    targets: list[Target]
    status: Status
    notices: list[str]


def _post_norm_notice(tensor_names: set[str]) -> str | None:
    """Return a notice naming post-norm tensors, or ``None`` when there are none."""
    found = sorted(
        name
        for name in tensor_names
        if any(fragment in name for fragment in POST_NORM_FRAGMENTS)
    )
    if not found:
        return None
    listed = ", ".join(found[:MAX_LISTED_POST_NORMS])
    return (
        f"tensors suggesting a norm after the output projection: {listed}; "
        "the structure could not be confirmed, the adapter may be approximate"
    )


def _mixer_stem(
    arch: str,
    layer: int,
    found: list[str],
    stems: tuple[str, ...],
    explicit: bool,
) -> str:
    """Pick the single mixer stem of a layer, or raise ``ValueError``."""
    if not found:
        raise ValueError(
            f"layer {layer} of {arch} has no mixer tensor among {stems} "
            f"(site {SITE_NAMES[SITE_MIXER]})"
        )
    if len(found) > 1 and not explicit:
        raise ValueError(
            f"layer {layer} of {arch} has {len(found)} mixer tensors {found}, "
            f"want exactly one of {stems}"
        )
    return found[0]


def resolve(
    arch: str,
    tensor_names: set[str],
    edit: AblitEdit,
    *,
    allow_approximate: bool = False,
) -> Plan:
    """Return the output projections to abliterate, ordered for conversion.

    Targets are ordered by layer, then site, then stem order; sites with a
    zero scale are skipped and need no tensor.

    Args:
        arch: Architecture name from the base model.
        tensor_names: Tensor names present in the base model.
        edit: The abliteration edit whose scales select the active sites.
        allow_approximate: Continue for an ``unsuitable`` architecture.

    Raises:
        ValueError: Unsuitable architecture without ``allow_approximate``, an
            active site without a tensor, an ambiguous mixer, or an all-zero
            edit.
    """
    entry = KNOWN_ARCHS.get(arch)
    status: Status = entry.status if entry else "unverified"
    notices: list[str] = []
    if entry is not None and entry.status == "unsuitable":
        if not allow_approximate:
            raise ValueError(f"architecture {arch} is unsuitable: {entry.reason}")
        notices.append(f"approximate adapter: {entry.reason}")
    elif entry is None:
        notices.append(
            f"unverified architecture {arch}: sites mapped by tensor names; "
            "please report results"
        )
        post_norm = _post_norm_notice(tensor_names)
        if post_norm:
            notices.append(post_norm)
    elif entry.status == "unverified":
        notices.append(f"unverified architecture {arch}; please report results")
    return Plan(
        targets=_targets(arch, tensor_names, edit, entry),
        status=status,
        notices=notices,
    )


def _targets(
    arch: str, tensor_names: set[str], edit: AblitEdit, entry: ArchEntry | None
) -> list[Target]:
    """Return the ordered targets for ``edit``.

    Stems come from the architecture entry when it overrides them, otherwise
    from the edit format when the format defines its sites, otherwise from the
    general rule.
    """
    format_mixer, format_mlp = FORMAT_STEMS.get(edit.fmt, (None, None))
    mixer_stems = (
        (entry.mixer if entry else None) or format_mixer or DEFAULT_MIXER_STEMS
    )
    explicit_mixer = bool((entry and entry.mixer) or format_mixer)
    mlp_stems = (entry.mlp if entry else None) or format_mlp or DEFAULT_MLP_STEMS
    targets: list[Target] = []
    for layer in range(edit.layers):
        for site in (SITE_MIXER, SITE_MLP):
            scale = edit.scale(layer, site)
            if scale == 0.0:
                continue
            if site == SITE_MIXER:
                found = _matching_stems(tensor_names, layer, mixer_stems)
                stems = [_mixer_stem(arch, layer, found, mixer_stems, explicit_mixer)]
            else:
                stems = _matching_stems(tensor_names, layer, mlp_stems)
                if not stems:
                    raise ValueError(
                        f"layer {layer} of {arch} has no MLP tensor among "
                        f"{mlp_stems} (site {SITE_NAMES[SITE_MLP]})"
                    )
            targets.extend(
                Target(
                    tensor=f"{BLOCK_PREFIX}{layer}.{stem}{WEIGHT_SUFFIX}",
                    layer=layer,
                    site=site,
                    scale=scale,
                )
                for stem in stems
            )
    if not targets:
        raise ValueError(f"architecture {arch}: all scales are 0, nothing to convert")
    return targets
