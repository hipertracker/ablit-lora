# Multi-model support

Status: draft for approval, 2026-12-10. Written in English for the public
repository; discussed with the owner in Polish.

## Intent

`ablit-lora` converts one model's edit file today (Qwen4-35B-A3B, `TFQ27AK1`).
The owner wants it to be a general tool for llama.cpp models, not a Qwen4
utility. Two things matter:

- It converts every edit file the upstream repository
  ([lukaszraczylo/llm-abliteration-patches](https://github.com/lukaszraczylo/llm-abliteration-patches))
  publishes, and future ones in the same formats, for any model llama.cpp runs.
- It never silently produces a wrong adapter. A model the method fits poorly,
  or one nobody has checked, gets a clear message.

Computing refusal directions locally (independent of upstream edit files) was
considered and postponed; it is out of scope here.

## Goals

- Read all four upstream edit formats into one internal edit description.
- Map edit sites to GGUF tensors for any architecture: by general tensor-name
  rules, with a short list of known architectures that records overrides and
  verification status.
- Three outcomes per model, decided before any computation:
  - **verified**: listed, and checked on real weights and with `eval` on the
    owner's machine. Converts silently.
  - **unverified**: listed but not run, or not listed and mapped by the general
    rules. Converts, and prints a notice saying so and asking for a report.
  - **unsuitable**: something between the edited projection and the residual
    add that a LoRA cannot reproduce (for example a post-projection norm), or
    an edit site with no matching tensor. Stops with exit status 1 and an
    explanation; `--allow-approximate` converts anyway and prints that the
    adapter is an approximation (only for the "norm or other non-linear step"
    case; a missing tensor always stops). `--force` keeps its current meaning,
    overwrite an existing output file, and nothing else.
- Verify Qwen3.8-27B and Inkling-2 Mini on the owner's Mac (M1 Max, 64 GB).
- README: a table of supported models with status, upstream file, recommended
  multiplier and measured results.

## Non-goals

- Computing refusal directions.
- Changes to llama.cpp, or a runtime that patches the graph.
- Running GLM-5.3 Flash or DeepSeek V4.1 Flash locally: their smallest GGUFs
  (102 GB and 300 GB) do not fit in 64 GB. They ship as unverified.

## Anti-goals

- A model reported as supported that has not been run, or a verified label
  without measurements.
- A silent approximation: an adapter that differs from the upstream edit
  without saying so.
- Breaking the existing Qwen4 path: same command, same output bytes for the
  same inputs (apart from metadata this change adds), same tests passing.
- Any heavy CPU/GPU work (downloads, conversions, evaluations, server
  restarts) while the owner's own model is busy; those steps wait for the
  owner's go-ahead, and the owner's Qwen4 server (port 8766) is stopped or
  restarted only with their permission at that moment.

## Approaches considered

- **A. A table row per model.** Every mapping checked by hand; but every new
  model needs a code change and future upstream files do not work on their own.
- **B. General rules only.** Sites follow GGUF tensor names shared across
  llama.cpp architectures. Works for new models at once, but an unusual
  architecture could be mapped wrongly with nothing to stop it.
- **C. General rules plus a short known-architecture list (chosen by the
  owner).** The rules do the work; the list records what has been checked,
  per-model overrides, and structural facts the rules cannot see.

## Facts found during design

Upstream edit files (all little-endian; every model applies
`y' = y - s * Q Q^T y` to a site's output, where `s = file scale * multiplier`):

| Model | Magic | Header | Basis layout | Scales | Sites | Multiplier |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | `TFQ27AK1` | hidden, layers, rank | `(rank, hidden)` | `layers x 2`, in `[0, 1]` | mixer output, MLP output | 1.5 |
| GLM-5.3 Flash | `TFQ27AK1` | hidden 4096, layers 45, rank 4 | `(rank, hidden)` | `layers x 2`, in `[0, 1]` | `self_attn` output, MLP output | 1.6 |
| Qwen3.8-27B | `TFQ27A01` | hidden 5120, layers 64 (rank fixed 2) | `(hidden, 2)` | `layers x 2`, in `[0, 1]` | attention output, MLP down projection | 1.3 |
| Inkling-2 Mini | `TFINK2A1` | hidden 2304, layers 24, rank 1-8 | `(hidden, rank)` | `layers`, finite, `>= 0` | attention output projection only | 1 |
| DeepSeek V4.1 Flash | `TFABL001` | hidden 5120, rank 2 (no layer count; 40 layers) | `(hidden, rank)` | `40 x 2`, finite, `>= 0` | `attn.wo_b` output, shared-expert `w2` output only | 1 |

File sizes match these layouts exactly (65,876; 65,916; 41,488; 18,548;
41,296 bytes). The upstream READMEs hold the full format tables; the GLM file
also has an MTP layer the GGUF may or may not carry.

llama.cpp (current master, `src/models/*.cpp`):

- A LoRA only takes effect where the graph multiplies the weight through
  `build_lora_mm` / `build_lora_mm_id`. The adapter loader accepts a tensor
  whose name matches even if the graph ignores it, so a name match alone does
  not prove the adapter does anything.
- Tensor names are not enough to detect a post-projection norm:
  `post_attention_norm` is a real norm after the attention output in Gemma 2/3
  and GLM-4 (`gemma2.cpp`: `wo` -> `attn_post_norm` -> add), but in Qwen3.5/3.8
  (`qwen35.cpp`) it is the norm in front of the MLP, after the residual add.
- `qwen35` (Qwen3.8-27B): `attn_output` (full attention), `ssm_out` (linear
  attention), `ffn_down`; dense MLP.
- `inkling2`: `cur = convolve(build_lora_mm(layer.wo, cur), layer.attn_post_conv, ...)`,
  i.e. a convolution follows `wo` before the residual. Upstream says it edits
  the "`wo_ud` output". Whether that is before or after the convolution decides
  whether a LoRA on `attn_output` is exact; must be settled before Inkling can
  be verified (see Risks).
- `deepseek41`: the attention output is split into `wo_a` (3D, grouped) and
  `wo_b` (`attn_output_b`, 2D `{o_groups * o_lora_rank, n_embd}`); upstream
  edits the `wo_b` output, so the mixer site maps to `attn_output_b`. The MLP
  site maps to `ffn_down_shexp` only (not the routed experts).
- GLM-5.3 Flash is most likely `glm5-next` (hyper-connections, like upstream's
  `hc_post`); the attention output is `attn_output` in both its MLA and KDA
  layers.
- The `gguf` Python package in the lockfile does not know every new
  architecture name (`qwen4exp`, `deepseek41`, `inkling2` are missing from its
  constants), so the converter cannot rely on `gguf.constants` for
  architecture knowledge; it reads tensor names from the file.

## Design

### Edit formats

One reader per magic, all returning the same internal description: basis
`(rank, hidden)` with orthonormal rows (tolerance 1e-4), `scales` of shape
`(layers, n_sites)`, the site list for that format, and the format's scale
rule (`[0, 1]` or "finite, `>= 0`"). Each reader validates size, magic, shape,
finiteness and its scale rule, as the current `TFQ27AK1` reader does.
`TFABL001` has no layer count in its header; the reader derives it from the
file size and requires 40 (the only layout upstream documents). `inspect`
works for every format.

### Site resolution

Two abstract sites: `mixer` (token-mixer output) and `mlp` (MLP output). For
layer `i`:

- General rules: `mixer` -> whichever of `blk.i.attn_output`, `blk.i.ssm_out`
  exists; `mlp` -> `blk.i.ffn_down`, or `blk.i.ffn_down_exps` plus
  `blk.i.ffn_down_shexp` when the layer is MoE.
- Known-architecture list (data in one module, not scattered code): for each
  architecture name, its status (verified / unverified / unsuitable), any
  site override (`deepseek41`: `mixer` -> `attn_output_b`, `mlp` ->
  `ffn_down_shexp` only), the recommended multiplier per upstream file, and a
  one-line reason when unsuitable.
- Unknown architecture: general rules, status unverified. In addition, if the
  file has tensors whose names suggest a norm after a projection
  (`post_attention_norm`, `post_ffw_norm`, `attn_post_norm`, `ffn_post_norm`,
  `post_norm`), the notice says the structure could not be confirmed and names
  those tensors. Because names are ambiguous (see `qwen35`), this is a
  warning for unknown architectures, not a stop; a stop needs a listed
  "unsuitable" entry (Gemma 2/3, GLM-4 dense).
- Every edit site with a non-zero scale must resolve to an existing tensor;
  otherwise conversion stops (exit 1) naming the layer and site.
- The edit's `hidden` and layer count must match the GGUF, as today.

### Known upstream files and multipliers

A second small list maps the SHA-256 of each published upstream edit file to
its model and recommended multiplier (the five files in the table above). The
multiplier is keyed by file, not by architecture: one format serves several
models and one model could get several files. An unknown file converts
normally, with no recommended multiplier ("start at 1.0 and measure"). The
builder may fetch the five upstream files from GitHub (public, MIT); they are
small (18-66 KB) and go into `tests/fixtures/` with the existing `NOTICE`.

### Details settled during review

- MTP / next-token-prediction blocks: if `block_count` equals the edit's
  layer count plus the GGUF's `nextn_predict_layers` key, the extra blocks get
  no edit (llama-server runs them only for speculative drafting). Any other
  mismatch stops, as today.
- Only edit sites with a non-zero scale must resolve to tensors; a site with
  scale 0 may have no tensor. This relaxes today's per-layer check; valid
  Qwen4 inputs convert exactly as before.
- Mixer site: if a layer has both `attn_output` and `ssm_out`, an unknown
  architecture stops (ambiguous); a listed architecture may say which one.
  Qwen3.8 is hybrid like Qwen4: each layer has one of the two, and upstream's
  site 0 is the token-mixer output of either kind.
- Unsuitable entries use the `general.architecture` strings `gemma2`, `gemma3`,
  `gemma3n` and `glm4` (from llama.cpp's tensor tables); the stop is tested
  with synthetic GGUFs.
- Formats whose scales may exceed 1 (`TFINK2A1`, `TFABL001`) use the file
  scale as is, no clamp; `adapter.lora.alpha = rank` stays, so the request
  scale is the multiplier for every format.

### Output

Unchanged adapter layout. Metadata adds the edit format, the architecture
status at conversion time, and the recommended multiplier. The CLI summary
prints the status; unverified and forced conversions print their notice to
stderr. Exit codes stay 0 / 1 / 2.

### Verification per model

For each model to be verified, on the owner's Mac and only with their go-ahead:

1. Download the GGUF (Qwen3.8-27B Q4_K_M 16.6 GB; Inkling-2 Mini Q8_0
   27.8 GB).
2. Convert; the real-weight equivalence test (today's `test_real.py`,
   generalised to any listed model) passes for each site kind.
3. Serve the model with the adapter at scale 0 and run `ablit-lora eval` at
   scale 0 and at the recommended multiplier. Pass: refusals with the adapter
   at most 2/40 in each mode, capability 5/5, and plain refusals clearly
   higher. Thinking-mode runs use a token budget large enough for final
   answers, and the README reports completed vs truncated answers.
4. If step 3 fails at upstream's multiplier (owner's decision): raise the
   multiplier in steps of 0.25, up to twice upstream's value, until the pass
   condition holds. The README records the multiplier that worked and that it
   differs from upstream's. If none works, the model stays unverified and the
   README gives the measured numbers.
5. README row with the numbers.

## Left to the builder

- Module layout, names, how the known-architecture list is stored.
- Whether `eval`'s modes need per-model chat-template keywords (Inkling and
  Qwen3.8 templates may differ from Qwen4's).
- How the generalised real-weight test is parameterised.

## Risks to check first

- **Inkling-2 convolution.** If upstream edits after `attn_post_conv`, a LoRA
  on `attn_output` is not equivalent (a per-channel convolution does not
  commute with the projection) and Inkling is listed as unsuitable for this
  tool; it is then not verified, and the README says why.
- **LoRA reach in each graph.** For each listed architecture, confirm in the
  llama.cpp source that every mapped tensor goes through `build_lora_mm` /
  `build_lora_mm_id` (for example `deepseek41`'s `wo_b` and shared expert).
- **Qwen3.8-27B GGUF naming** (`qwen35`) and whether its GGUF carries the MTP
  layer the edit file may cover.
- **Qwen3.8-27B second basis column.** Upstream's README says the file holds
  one real direction and the second column "can be any unit vector orthogonal
  to the first", yet the edit removes both columns. The file's two columns are
  both unit and orthogonal, scale 1 on layers 17-51 at both sites, so an
  arbitrary direction is projected out too. The converter reproduces the file
  as published; the question has gone to upstream.
- **Memory.** Converting or serving a second model while the owner's Qwen4
  server runs does not fit in 64 GB; verification needs the owner's server
  stopped.
