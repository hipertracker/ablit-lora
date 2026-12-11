# Design

## Goal

[llm-abliteration-patches](https://github.com/lukaszraczylo/llm-abliteration-patches)
removes refusals from a model by projecting a small "refusal subspace" out of the
outputs of selected layers. It ships the subspace as an edit file in one of four
formats (`TFQ27AK1`, `TFQ27A01`, `TFINK2A1`, `TFABL001`). It applies the edits with
vLLM plugins for most models and with TensorFold for Inkling-2 Mini; either route
needs an NVIDIA GPU.

`ablit-lora` brings the same edit to llama.cpp, so it runs on a Mac or any other
machine llama.cpp supports, with these constraints:

- No changes to llama.cpp: stock `llama-server` must load the result.
- One copy of the weights: the edited and the plain model share one process.
- Switchable per request, at no cost to plain requests.
- Exact for the GGUF in use, not a trained approximation.
- Works from the GGUF the user already has; no download of full-precision weights.

## Approaches considered

1. **LoRA adapter, switched by the request's `lora` field (chosen).** Works with
   stock llama.cpp. The first switch on a long prompt re-reads that prompt once.
2. A llama-server change that maps a model name to a LoRA setting. The same
   result for clients that pick models by name, but it means a fork or an
   upstream patch; client configuration (for example omp's `compat.extraBody`)
   already does this.
3. Two server processes, one per variant. Two KV caches, and two copies of the
   weights unless mmap sharing holds; does not fit in 64 GB.
4. Baking the edit into the weights and quantizing again. No switching, a second
   full model file, and the re-quantization rounds away much of the small edit.

## The edit file

All formats are little-endian, start with an 8-byte ASCII magic that selects the
parser, and hold one orthonormal basis (all values finite) and a scale per site.
Orthonormality is checked like the upstream loader of each format: `TFINK2A1`
and `TFABL001` require every squared row norm (the Gram diagonal) within 1e-4 of
1, `TFQ27AK1` and `TFQ27A01` require every row norm within 1e-4 of 1; all four
require off-diagonal products within 1e-4 of 0. `rank` must be at least 1 and at most the
format's limit and at most `hidden`. A file whose size differs from the formula
is rejected.

| Magic | Header after the magic | Basis | Scales | Size in bytes | Rank |
|---|---|---|---|---|---|
| `TFQ27AK1` | `u32 hidden`, `u32 layers`, `u32 rank` | `f32 [rank, hidden]` | `f32 [layers, 2]`, each in `[0, 1]` | `20 + 4 * (rank * hidden + 2 * layers)` | 1 to 64 |
| `TFQ27A01` | `u32 hidden`, `u32 layers` | `f32 [hidden, 2]` | `f32 [layers, 2]`, each in `[0, 1]` | `16 + 4 * (2 * hidden + 2 * layers)` | fixed 2 |
| `TFINK2A1` | `u32 hidden`, `u32 layers`, `u32 rank` | `f32 [hidden, rank]` | `f32 [layers]`, finite and `>= 0` | `20 + 4 * (rank * hidden + layers)` | 1 to 8 |
| `TFABL001` | `u32 hidden`, `u32 rank` | `f32 [hidden, rank]` | `f32 [40, 2]`, finite and `>= 0` | `16 + 4 * (rank * hidden + 80)` | 1 to 64 (converter; upstream fixes 2) |

Scale columns: column 0 scales the token-mixer site, column 1 the MLP site.

Format notes:

- `TFQ27AK1` stores the basis as `[rank, hidden]`; the other three store it as
  `[hidden, rank]` and the parser transposes it. `TFQ27A01` has no rank field:
  the rank is always 2.
- `TFINK2A1` has one scale per layer, which belongs to the mixer site; the MLP
  column is all zero, so no MLP site is edited.
- `TFABL001` has no layers field: the layer count is always 40. Upstream fixes
  the hidden size at 5120 and the rank at 2; the converter accepts any hidden
  size and rank 1 to 64 (its own widening, only the DeepSeek V4.1 Flash file
  has been seen). Its scales are
  not limited to 1 (the DeepSeek V4.1 Flash file goes up to 1.93), so the
  `[0, 1]` rule does not apply. The sites the format edits are
  the final attention projection (`attn_output_b`) and the shared expert only
  (see Site resolution).
- A scale of 0 means no edit at that site; the site gets no tensors.

The upstream Qwen4-35B-A3B file (`TFQ27AK1`) has rank 8, is 65,876 bytes, and has
SHA-256 `b217df4b7082dc623b4c879c64c61817e566bd722a7b256515d82c7a47051e08`.
Upstream deploys it with a multiplier of 1.5.

## The math

For an output projection `y = W x` (`W` is `hidden x in`) at a site with scale
`s`, the edit is

```
y' = y - s * Q^T Q y = (W + B A) x,   A = Q W   (rank x in),   B = -s Q^T   (hidden x rank)
```

`W` is dequantized from the same GGUF the server runs, so `W + B A` reproduces
the edit on that model's own outputs. The quantized weights are never rounded
again: the server keeps them as they are and adds the low-rank term, stored in
f16 by default or f32 with `--dtype f32`.

The adapter sets `adapter.lora.alpha = rank`, so llama.cpp's effective scale
(`request scale * alpha / rank`) equals the request scale. The request scale
plays the role of upstream's multiplier: the per-file recommended multiplier
(1.5 for Qwen4-35B-A3B) applies the edit as deployed, 0 turns it off.

This holds for linear output projections without a bias. A LoRA has no bias
term, so a projection `y = W x + b` is reproduced only if `Q b` is (nearly) zero;
otherwise the edit differs by `-s Q^T Q b`. The converter loads the bias of every
target (`blk.N.<stem>.bias`) and treats the site as approximate when
`||Q b|| > 1e-6 ||b||`: conversion stops unless `--allow-approximate` is given,
then it prints a notice naming up to three such tensors. The architecture's
status does not change.

- Routed experts: each expert `e` gets its own `A_e = Q W_e`. `B` is the same for
  every expert, but llama.cpp expects a 3D tensor, so it is repeated per expert.
- Shared expert: `A = Q W_shexp`, `B = -s_mlp Q^T`. The sigmoid gate multiplies
  the shared expert's output after the projection, which is linear, so the edit
  still holds.
- A site with scale 0 gets no tensors.

## Qwen4-35B-A3B (`qwen4exp`)

40 layers, hidden size 2048, every layer MoE (256 experts, 8 active, expert FFN
512, one shared expert). Every fourth layer uses full attention
(`attn_output`), the others linear attention (`ssm_out`).

| Site | Scale | Tensors in layer `i` |
|---|---|---|
| Token mixer | `S[i, 0]` | `blk.i.attn_output.weight` or `blk.i.ssm_out.weight` |
| MLP | `S[i, 1]` | `blk.i.ffn_down_exps.weight`, `blk.i.ffn_down_shexp.weight` |

Upstream edits the mixer output and the MLP output (routed and shared parts
separately, which by linearity edits their sum). In llama.cpp's `qwen4exp` graph
these are the outputs of the tensors above, and nothing non-linear sits between
them and the residual combine, so a LoRA on these tensors applies the same edit.

## Site resolution

`resolve` in `ablit_lora/arch.py` maps each active site of the edit to
output-projection tensors of the base GGUF, by `general.architecture` and tensor
names. Rules, in order:

1. Look the architecture up in `KNOWN_ARCHS` (`ablit_lora/known.py`).
2. An `unsuitable` architecture stops with an error, unless
   `--allow-approximate` is given; then conversion continues and prints
   `approximate adapter: <reason>`.
3. An architecture missing from `KNOWN_ARCHS` is `unverified` and prints
   `unverified architecture <arch>: sites mapped by tensor names; please report results`.
   If any tensor name contains `post_attention_norm`, `post_ffw_norm`,
   `attn_post_norm`, `ffn_post_norm` or `post_norm`, it also prints
   `tensors suggesting a norm after the output projection: <up to 3 names>; the
   structure could not be confirmed, the adapter may be approximate`.
4. A listed `unverified` architecture prints
   `unverified architecture <arch>; please report results`.
5. For every layer and every site with a non-zero scale, the tensors are
   `blk.<layer>.<stem>.weight`. The stems come from the architecture's entry when
   it overrides them, otherwise from the edit format when the format defines its
   sites (`TFABL001`: mixer `attn_output_b`, MLP `ffn_down_shexp` only), otherwise
   from the general rule. By the general rule the mixer site takes exactly one of
   `attn_output`, `ssm_out`; a layer with none, or with more than one, is an
   error. The MLP site takes every stem present among `ffn_down_exps`,
   `ffn_down_shexp`, `ffn_down` (a MoE layer gets both the routed and the shared
   expert); a layer with none is an error. An edit whose scales are all zero is
   an error.
6. Before `resolve` runs, `convert` checks that the edit's hidden size equals the
   GGUF's embedding length and that the edit's layer count equals the block
   count, or the block count minus `nextn_predict_layers`. The extra
   multi-token-prediction blocks are not edited. The GGUF's integer keys must be
   scalar integers; the embedding length and block count must be positive and
   `nextn_predict_layers` must lie in `0..block count - 1`.

Known architectures:

| Architecture | Status | Notes |
|---|---|---|
| `qwen4exp` | verified | general rules |
| `qwen35` | verified | general rules |
| `inkling2_loop` | verified | general rules |
| `glm5-next`, `inkling2` | unverified | general rules |
| `deepseek41` | unverified | mixer stem `attn_output_b` only, MLP stem `ffn_down_shexp` only |
| `gemma2`, `gemma3`, `gemma3n`, `glm4` | unsuitable | a norm follows the output projection |

The override for `deepseek41` replaces the general stems: its attention has two
output projections in sequence (`wo_a`, then `wo_b`), and the edit is applied to
`attn_output_b`, the last one.

Known upstream files, matched by the SHA-256 of the edit file (from
`KNOWN_FILES`):

| Model | Architecture | Multiplier |
|---|---|---|
| Qwen4-35B-A3B | `qwen4exp` | 1.5 |
| GLM-5.3 Flash | `glm5-next` | 1.6 |
| Qwen3.8-27B | `qwen35` | 1.3 |
| Inkling-2 Mini | `inkling2_loop` | 1 |
| DeepSeek V4.1 Flash | `deepseek41` | 1 |

A known file used with a base of another architecture prints
`edit file published for <model> (<arch>), base is <base arch>`. The multiplier
goes into the adapter as `ablit.multiplier.recommended`, and the adapter also
records `ablit.edit.format`, `ablit.arch.status` and `ablit.scale.note`.

### The `post_attention_norm` naming caveat

The tensor name `post_attention_norm` does not mean the same thing everywhere. In
gemma2, gemma3 and glm4 it is a real norm applied to the attention output before
the residual add, which breaks the linear edit. In `qwen35` the same name is the
norm in front of the MLP, which is harmless. For that reason the name alone only
triggers a notice for unknown architectures, and the `unsuitable` list is
explicit.

Adding an architecture needs no code if the general rules fit: it is tried as an
unverified architecture. Add an entry to `KNOWN_ARCHS` in `ablit_lora/known.py`
to override the mixer or MLP stems, or to set a status (`verified`, `unverified`
or `unsuitable`). Add a `KNOWN_FILES` entry to make a new upstream edit file
recognizable.

## llama.cpp behaviour this relies on

Checked in the llama.cpp source and on a running server:

- Adapters with scale 0 are left out of the compute graph, so plain requests
  cost nothing (measured: 41.6 tok/s without the adapter, 42.5 with it loaded at
  scale 0).
- `--lora-scaled FILE:0` sets the global scale to 0. `--lora-init-without-apply`
  does not: it only skips the first apply, the global scale stays 1.0, and every
  request without a `lora` field gets the adapter.
- A request may carry `"lora": [{"id": 0, "scale": 1.5}]`; without the field the
  global setting applies.
- A slot whose LoRA set changes drops its cached prompt. The RAM prompt cache
  (`--cache-ram`) keeps entries per LoRA set, so after the first switch, switching
  back and forth on the same prompt is fast (measured 0.2 to 0.6 s on 53K
  tokens).
- Slot save files do not record the LoRA set, and a restore keeps the slot's
  in-memory set. See the README's Limitations for the order that keeps a restored
  prompt.
- LoRA on 3D expert tensors is supported (`mul_mat_id` on `lora_a` / `lora_b`).
  ggml shapes: 2D `lora_a [in, rank]`, `lora_b [rank, out]`; 3D
  `lora_a [in, rank, experts]`, `lora_b [rank, out, experts]`.

### LoRA reach

A LoRA only takes effect where the graph multiplies through `build_lora_mm`,
`build_lora_mm_id`, `build_ffn` or `build_moe_ffn`; the loader accepts any
name-matched tensor even when the graph ignores it, so this was checked per
architecture (llama.cpp master on 2026-12-10; the exact commit was not
recorded, so line numbers may have drifted):

- `qwen4exp`: `wo` and `ssm_out` through `build_lora_mm` (lines 1206, 1338);
  MLP through `build_ffn` / `build_moe_ffn`.
- `qwen35`: `wo` line 362, `ssm_out` line 499 through `build_lora_mm`;
  `ffn_down` through `build_ffn`.
- `inkling2`: `wo` through `build_lora_mm`, then
  `convolve(..., attn_post_conv, ...)` (line 400). The LoRA edits the projection
  output before the convolution. Upstream applies its edit right after the
  `wo_ud` linear call, before `attn_post_conv` (patch
  `0034-feat-inkling2-apply-the-abliteration-edit-at-every-a.patch` of
  `inkling-2-mini/gb10/tensorfold`), so the positions match.
- `inkling2_loop` (the architecture Inkling-2 Mini GGUFs report; llama.cpp
  1579b0254, build 12977): a loop core re-runs blocks `[core_start, core_end)`
  `n_passes` times. `post_arch_tensors` in `src/models/inkling2-loop.cpp` shares
  the physical weights across loop slots (`layers[il] = layers[layer_phys(il)]`),
  and `build_lora_mm` calls `get_weight(w)` (`src/llama-adapter.cpp:140-148`),
  which builds `std::string name(w->name)` and looks it up in `ab_map`. Loop
  slots share the same physical tensor, so the name is the same and the lookup
  succeeds on every pass: the adapter applies on every pass, as upstream's
  module-level edit does. `src/models/inkling2.cpp:393` is
  `convolve(build_lora_mm(layer.wo, cur), attn_post_conv, ...)`, so the edit
  position before the post-convolution holds.
- `deepseek41`: `wo_a` line 939 and `wo_b` line 943 through `build_lora_mm`;
  shared expert through `build_ffn` (line 1216).
- `glm5-next`: `wo` lines 865 and 1071 through `build_lora_mm`; MLP through
  `build_ffn` / `build_moe_ffn`.

`src/llama-graph.cpp`: `build_ffn` applies `down` with `build_lora_mm` (line
2353); `build_moe_ffn` applies `down_exps` with `build_lora_mm_id` (line 2751).

The GLM-5.3 Flash GGUF (unsloth UD-IQ2_XXS) reports
`general.architecture = glm5-next`, `block_count = 46`,
`embedding_length = 4096`, `nextn_predict_layers = 1`: 45 edited layers plus one
multi-token prediction layer.

## Verification

- Unit tests with random weights and orthonormal bases check `(W + B A) x`
  against `y - s Q^T Q y` and the rejection of malformed edit files and
  mismatched models.
- `tests/test_real.py` (opt-in, `-m real`) checks a converted adapter against the
  real base weights: for the lowest-layer target of each tensor stem it compares
  the adapter's own contribution `B(Ax)` with `-s Q^T Q (W x)`, on 2D tensors and
  on three probed experts of 3D tensors, and skips a kind the plan does not
  contain. An earlier version of this test (comparing the full output) ran against
the real Qwen4-35B-A3B Q4_K_M weights; the current delta comparison has run
against the real Qwen3.8-27B UD-Q4_K_M weights (2D targets only; the 3D check
was skipped, the model is dense) and against the real Inkling-2 Mini Q8_0
weights (2D targets only; the edit file has no MLP site, so no 3D target).
- `ablit-lora eval` measures refusals and capability with upstream's prompts
  and markers; results are in the README.
