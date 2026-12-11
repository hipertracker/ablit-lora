"""Tests for the architecture table and target planning."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import make_edit_bytes, make_edit_bytes_for

from ablit_lora.arch import (
    DEFAULT_MIXER_STEMS,
    DEFAULT_MLP_STEMS,
    Plan,
    Target,
    resolve,
)
from ablit_lora.edit import SITE_MIXER, SITE_MLP, AblitEdit, parse_edit
from ablit_lora.known import KNOWN_ARCHS, ArchEntry

HIDDEN = 16
LAYERS = 2
RANK = 2
MIXER_BY_LAYER = {0: "ssm_out", 1: "attn_output"}
MLP_STEMS = ("ffn_down_exps", "ffn_down_shexp", "ffn_down")


def _edit(scales: list[list[float]]) -> AblitEdit:
    """Return a synthetic edit with the given per-layer site scales."""
    return parse_edit(
        make_edit_bytes(HIDDEN, LAYERS, RANK, np.array(scales, dtype=np.float32))
    )


def _names(
    mixers: dict[int, str],
    mlp_stems: tuple[str, ...] = MLP_STEMS,
) -> set[str]:
    """Return base tensor names for ``LAYERS`` layers with the given stems."""
    names = {
        f"blk.{layer}.{stem}.weight" for layer in range(LAYERS) for stem in mlp_stems
    }
    names.update(f"blk.{layer}.{stem}.weight" for layer, stem in mixers.items())
    return names


def test_arch_table() -> None:
    assert DEFAULT_MIXER_STEMS == ("attn_output", "ssm_out")
    assert DEFAULT_MLP_STEMS == ("ffn_down_exps", "ffn_down_shexp", "ffn_down")
    edit = _edit([[1.0, 1.0], [1.0, 1.0]])

    plan = resolve("qwen4exp", _names(MIXER_BY_LAYER), edit)

    stems = {t.tensor.split(".")[2] for t in plan.targets}
    assert stems == set(DEFAULT_MIXER_STEMS) | set(DEFAULT_MLP_STEMS)


def test_plan_targets_order() -> None:
    edit = _edit([[0.5, 0.25], [0.75, 0.125]])
    names = _names(MIXER_BY_LAYER) | {"blk.0.attn_q.weight", "output.weight"}

    targets = resolve("qwen4exp", names, edit).targets

    assert targets == [
        Target(tensor="blk.0.ssm_out.weight", layer=0, site=SITE_MIXER, scale=0.5),
        Target(tensor="blk.0.ffn_down_exps.weight", layer=0, site=SITE_MLP, scale=0.25),
        Target(
            tensor="blk.0.ffn_down_shexp.weight", layer=0, site=SITE_MLP, scale=0.25
        ),
        Target(tensor="blk.0.ffn_down.weight", layer=0, site=SITE_MLP, scale=0.25),
        Target(tensor="blk.1.attn_output.weight", layer=1, site=SITE_MIXER, scale=0.75),
        Target(
            tensor="blk.1.ffn_down_exps.weight", layer=1, site=SITE_MLP, scale=0.125
        ),
        Target(
            tensor="blk.1.ffn_down_shexp.weight", layer=1, site=SITE_MLP, scale=0.125
        ),
        Target(tensor="blk.1.ffn_down.weight", layer=1, site=SITE_MLP, scale=0.125),
    ]


def test_zero_scale_mixer_skipped() -> None:
    edit = _edit([[0.5, 0.25], [0.0, 0.125]])
    names = _names(MIXER_BY_LAYER)

    targets = resolve("qwen4exp", names, edit).targets

    tensors = [target.tensor for target in targets]
    assert len(targets) == 7
    assert "blk.1.attn_output.weight" not in tensors
    assert tensors[:4] == [
        "blk.0.ssm_out.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_down_shexp.weight",
        "blk.0.ffn_down.weight",
    ]
    assert all(target.scale == 0.125 for target in targets[4:])


def test_unknown_arch() -> None:
    edit = _edit([[1.0, 1.0], [1.0, 1.0]])

    plan = resolve("qwen3", _names(MIXER_BY_LAYER), edit)

    assert plan.status == "unverified"
    assert plan.notices == [
        "unverified architecture qwen3: sites mapped by tensor names; "
        "please report results"
    ]


def test_layer_with_both_mixers() -> None:
    edit = _edit([[1.0, 1.0], [1.0, 1.0]])
    names = _names(MIXER_BY_LAYER) | {"blk.0.attn_output.weight"}

    with pytest.raises(ValueError, match="layer 0"):
        resolve("qwen4exp", names, edit).targets


def test_layer_without_mixer() -> None:
    edit = _edit([[1.0, 1.0], [1.0, 1.0]])
    names = _names({0: "ssm_out"})

    with pytest.raises(ValueError, match="layer 1"):
        resolve("qwen4exp", names, edit).targets


def test_layer_without_mlp() -> None:
    edit = _edit([[1.0, 1.0], [1.0, 1.0]])
    names = _names(MIXER_BY_LAYER, mlp_stems=("ffn_down_exps",))
    names.discard("blk.0.ffn_down_exps.weight")

    with pytest.raises(ValueError, match="layer 0"):
        resolve("qwen4exp", names, edit).targets


def test_all_zero_scales() -> None:
    edit = _edit([[0.0, 0.0], [0.0, 0.0]])

    with pytest.raises(ValueError, match="qwen4exp"):
        resolve("qwen4exp", _names(MIXER_BY_LAYER), edit).targets


def test_qwen4exp_targets_unchanged() -> None:
    edit = _edit([[0.5, 0.25], [0.75, 0.125]])

    plan = resolve("qwen4exp", _names(MIXER_BY_LAYER), edit)

    assert isinstance(plan, Plan)
    assert plan.status == "verified"
    assert plan.notices == []
    assert plan.targets[0] == Target(
        tensor="blk.0.ssm_out.weight", layer=0, site=SITE_MIXER, scale=0.5
    )
    assert len(plan.targets) == 8


def test_unknown_arch_general_rules() -> None:
    edit = _edit([[0.5, 0.25], [0.75, 0.125]])
    names = {
        f"blk.{layer}.{stem}.weight"
        for layer in range(LAYERS)
        for stem in ("attn_output", "ffn_down")
    }

    plan = resolve("llama", names, edit)

    assert plan.status == "unverified"
    assert len(plan.notices) == 1
    assert [(t.tensor, t.site) for t in plan.targets] == [
        ("blk.0.attn_output.weight", SITE_MIXER),
        ("blk.0.ffn_down.weight", SITE_MLP),
        ("blk.1.attn_output.weight", SITE_MIXER),
        ("blk.1.ffn_down.weight", SITE_MLP),
    ]


def test_post_norm_names_warn() -> None:
    edit = _edit([[1.0, 1.0], [1.0, 1.0]])
    names = {
        f"blk.{layer}.{stem}.weight"
        for layer in range(LAYERS)
        for stem in ("attn_output", "ffn_down")
    } | {"blk.0.post_attention_norm.weight"}

    plan = resolve("llama", names, edit)

    assert plan.targets
    assert len(plan.notices) == 2
    assert "blk.0.post_attention_norm.weight" in plan.notices[1]
    assert "could not be confirmed" in plan.notices[1]


def test_qwen35_post_norm_no_warning() -> None:
    edit = _edit([[1.0, 1.0], [1.0, 1.0]])
    names = _names(MIXER_BY_LAYER, ("ffn_down",)) | {"blk.0.post_attention_norm.weight"}

    plan = resolve("qwen35", names, edit)

    assert plan.status == "verified"
    assert plan.notices == []


def test_inkling2_loop_verified_no_notices() -> None:
    edit = _edit([[1.0, 0.0], [1.0, 0.0]])
    names = _names(MIXER_BY_LAYER, ())

    plan = resolve("inkling2_loop", names, edit)

    assert plan.status == "verified"
    assert plan.notices == []


def test_post_norm_notice_lists_at_most_three() -> None:
    edit = _edit([[1.0, 1.0], [1.0, 1.0]])
    names = {
        f"blk.{layer}.{stem}.weight"
        for layer in range(LAYERS)
        for stem in ("attn_output", "ffn_down", "post_ffw_norm", "post_norm")
    }

    plan = resolve("llama", names, edit)

    assert len(plan.notices) == 2
    assert sum("blk." in part for part in plan.notices[1].split(",")) == 3


def test_unsuitable_stops() -> None:
    edit = _edit([[1.0, 1.0], [1.0, 1.0]])

    with pytest.raises(ValueError, match="gemma2.*post_attention_norm"):
        resolve("gemma2", _names(MIXER_BY_LAYER), edit)


def test_unsuitable_allowed() -> None:
    edit = _edit([[1.0, 1.0], [1.0, 1.0]])

    plan = resolve("gemma2", _names(MIXER_BY_LAYER), edit, allow_approximate=True)

    assert plan.status == "unsuitable"
    assert plan.targets
    assert any(n.startswith("approximate adapter:") for n in plan.notices)


def test_deepseek_overrides() -> None:
    edit = _edit([[1.0, 1.0], [1.0, 1.0]])
    names = {
        f"blk.{layer}.{stem}.weight"
        for layer in range(LAYERS)
        for stem in (
            "attn_output_b",
            "attn_output_a",
            "ffn_down_exps",
            "ffn_down_shexp",
        )
    }

    plan = resolve("deepseek41", names, edit)

    assert plan.status == "unverified"
    assert plan.notices == ["unverified architecture deepseek41; please report results"]
    assert {t.tensor.split(".")[2] for t in plan.targets} == {
        "attn_output_b",
        "ffn_down_shexp",
    }


def test_explicit_mixer_first_listed_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        KNOWN_ARCHS,
        "twostem",
        ArchEntry(status="unverified", mixer=("attn_output_b", "attn_output_a")),
    )
    edit = _edit([[1.0, 0.0], [1.0, 0.0]])
    names = {
        f"blk.{layer}.{stem}.weight"
        for layer in range(LAYERS)
        for stem in ("attn_output_b", "attn_output_a")
    }

    plan = resolve("twostem", names, edit)

    assert [t.tensor for t in plan.targets] == [
        "blk.0.attn_output_b.weight",
        "blk.1.attn_output_b.weight",
    ]


def test_zero_scale_site_needs_no_tensor() -> None:
    edit = _edit([[1.0, 0.0], [1.0, 0.0]])
    names = {f"blk.{layer}.attn_output.weight" for layer in range(LAYERS)}

    plan = resolve("llama", names, edit)

    assert [t.site for t in plan.targets] == [SITE_MIXER, SITE_MIXER]


def test_missing_tensor_for_active_site() -> None:
    layers = 4
    edit = parse_edit(
        make_edit_bytes(HIDDEN, layers, RANK, np.ones((layers, 2), dtype=np.float32))
    )
    names = {f"blk.{layer}.attn_output.weight" for layer in range(layers)}
    names |= {f"blk.{layer}.ffn_down.weight" for layer in range(layers - 1)}

    with pytest.raises(ValueError, match="layer 3.*mlp"):
        resolve("llama", names, edit)


def test_ambiguous_mixer_unknown_arch() -> None:
    edit = _edit([[1.0, 1.0], [1.0, 1.0]])
    names = _names(MIXER_BY_LAYER) | {"blk.0.attn_output.weight"}

    with pytest.raises(ValueError, match="layer 0"):
        resolve("llama", names, edit)


def _tfabl001_edit(active: dict[int, tuple[float, float]]) -> AblitEdit:
    """Return a TFABL001 edit (40 layers) with the given per-layer scales."""
    scales = np.zeros((40, 2), dtype=np.float32)
    for layer, pair in active.items():
        scales[layer] = pair
    return parse_edit(make_edit_bytes_for("TFABL001", HIDDEN, 40, RANK, scales))


def test_tfabl001_sites_follow_the_format_on_unlisted_arch() -> None:
    edit = _tfabl001_edit({0: (0.0, 1.0)})
    names = {
        f"blk.0.{stem}.weight"
        for stem in ("attn_output_b", "ffn_down_exps", "ffn_down_shexp")
    }

    plan = resolve("unlisted-moe", names, edit)

    assert [t.tensor for t in plan.targets] == ["blk.0.ffn_down_shexp.weight"]


def test_tfabl001_mixer_is_the_final_projection_on_unlisted_arch() -> None:
    edit = _tfabl001_edit({0: (1.0, 0.0)})
    names = {
        f"blk.0.{stem}.weight"
        for stem in ("attn_output_b", "attn_output_a", "attn_output")
    }

    plan = resolve("unlisted-moe", names, edit)

    assert [t.tensor for t in plan.targets] == ["blk.0.attn_output_b.weight"]


def test_arch_override_wins_over_tfabl001_sites(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        KNOWN_ARCHS, "custom", ArchEntry(status="unverified", mlp=("ffn_down_exps",))
    )
    edit = _tfabl001_edit({0: (0.0, 1.0)})
    names = {f"blk.0.{stem}.weight" for stem in ("ffn_down_exps", "ffn_down_shexp")}

    plan = resolve("custom", names, edit)

    assert [t.tensor for t in plan.targets] == ["blk.0.ffn_down_exps.weight"]
