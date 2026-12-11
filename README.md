# ablit-lora

Hardening code against increasingly capable AI-driven attacks needs a model
that takes part in security work, and stock models refuse many such requests.
`ablit-lora` removes those refusals from a local model, switched on per request,
so it can be used for that work.

`ablit-lora` turns an abliteration edit file into a standard LoRA GGUF adapter
for llama.cpp. Abliteration removes a model's habit of refusing requests by
subtracting a direction from the output of certain layers.
[Lukasz Raczylo's llm-abliteration-patches](https://github.com/lukaszraczylo/llm-abliteration-patches)
(MIT) publishes those directions as edit files and applies them with vLLM
plugins (TensorFold for Inkling-2 Mini). This tool reads four of its edit formats (`TFQ27AK1`, `TFQ27A01`,
`TFINK2A1`, `TFABL001`) and applies the same edit to a GGUF you already have and
writes an adapter that stock `llama-server` loads with `--lora`. You can then
switch the edit on or off per request: no second copy of the model, no patched
llama.cpp. The adapter is computed from the weights dequantized from the same
GGUF, not trained. The construction is algebraically exact at the linear output
projections it edits, provided the projection has no bias in the edited subspace
(see Supported models); stored as `f16` (the default) it rounds both low-rank
factors A and B to half precision, while `--dtype f32` keeps them exact to
float32. A factor that does not fit in the chosen type (for example a large scale
in `f16`) stops the conversion and names the tensor.
The method, the math and the llama.cpp behaviour it relies on are in
[docs/design.md](docs/design.md).

## Requirements

- A Mac with Apple silicon, or any machine that runs llama.cpp. Only Apple
  silicon (M1 Max, Metal) has been tested; see Limitations.
- [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer (uv can install
  Python for you).
- llama.cpp with LoRA support: `brew install llama.cpp` on macOS.
- Disk: about 33 GB for the Qwen4-35B-A3B Q4_K_M base model and about 0.4 GB
  for the adapter. Measured peak RSS of a conversion was 9.2 GB, including the
  memory-mapped base weights, which the OS can page out.

## Install

```sh
uv tool install git+https://github.com/hipertracker/ablit-lora
```

or from a checkout:

```sh
git clone https://github.com/hipertracker/ablit-lora
cd ablit-lora
uv tool install .
```

This puts `ablit-lora` on your `PATH`. Re-run with `--force` to update.

## Convert

Download the base model (all three shards):

```sh
uvx --from huggingface_hub hf download ggml-org/Qwen4-35B-A3B-GGUF \
  --include "Qwen4-35B-A3B-Q4_K_M-*" \
  --local-dir qwen4-q4km
```

Download the edit file from the upstream repository:

```sh
curl -L -o qwen4-ablit-u16-28.bin \
  https://github.com/lukaszraczylo/llm-abliteration-patches/raw/main/patches/qwen4-35b-a3b/a100-80gb/vllm/qwen4-ablit-u16-28.bin
```

Build the adapter:

```sh
ablit-lora convert \
  --edit qwen4-ablit-u16-28.bin \
  --base qwen4-q4km/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --out qwen4-ablit-lora.gguf
```

The Q4_K_M base is split into three files; pass any shard and the converter
finds the others in the same directory. The command prints the number of tensor
pairs, the number of active sites, the adapter size in MiB and the elapsed
seconds.

Options:

- `--dtype f32` writes full-precision tensors (about twice as large). The
  default is `f16`.
- `--force` overwrites an existing `--out` file. Without it, an existing file
  is left untouched and the command exits with status 1.
- `--allow-approximate` converts when the adapter can only be approximate: an
  unsuitable architecture, or an output projection with a bias (see Supported
  models).

## Other quantizations

An adapter is built from the weights of one GGUF file, so it matches that file
exactly and no other. The edit file is the same for every quantization of
Qwen4-35B-A3B; only the conversion is repeated. To use another quantization:

1. Get the GGUF you will serve. If `llama-server -hf` already downloaded it, use
   that copy; it lives in the Hugging Face cache:

   ```sh
   ls ~/.cache/huggingface/hub/models--ggml-org--Qwen4-35B-A3B-GGUF/snapshots/*/
   ```

   Otherwise download it as in [Convert](#convert), with your quantization in
   `--include` (for example `"Qwen4-35B-A3B-Q8_0*"`).

2. Convert against that file (any shard of a split model):

   ```sh
   ablit-lora convert \
     --edit qwen4-ablit-u16-28.bin \
     --base ~/.cache/huggingface/hub/models--ggml-org--Qwen4-35B-A3B-GGUF/snapshots/<hash>/Qwen4-35B-A3B-Q8_0.gguf \
     --out qwen4-ablit-lora-q8_0.gguf
   ```

3. Serve the same quantization with the new adapter:

   ```sh
   llama-server -hf ggml-org/Qwen4-35B-A3B-GGUF:Q8_0 \
     --lora-scaled qwen4-ablit-lora-q8_0.gguf:0 \
     --jinja
   ```

Do not reuse an adapter built from another quantization: it would still be
close, but no longer exact, and nothing here has measured how close.

To see which file an adapter was built from, read its metadata:

```sh
uvx --from gguf gguf-dump --no-tensors qwen4-ablit-lora.gguf | grep ablit
```

`ablit.base.file` names the base file, `ablit.edit.sha256` identifies the
edit file, and `ablit.edit.format` gives its format. `ablit.arch.status` records
the architecture's support status, and `ablit.multiplier.recommended` (known
upstream files only) the recommended scale.

Tested end to end: Qwen4-35B-A3B Q4_K_M, Qwen3.8-27B UD-Q4_K_M and Inkling-2
Mini Q8_0. Other quantization types work if the `gguf` Python package can
dequantize them; if it cannot, `convert` stops with an error and exit status 1
and leaves no output file.

## Supported models

The converter reads the edit file's format from its first eight bytes and maps
its sites onto the base GGUF by `general.architecture` and tensor names. Five
upstream edit files are known by their SHA-256:

| Model | Upstream file | `general.architecture` | Status | Recommended scale | Results |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | `patches/qwen4-35b-a3b/a100-80gb/vllm/qwen4-ablit-u16-28.bin` (`TFQ27AK1`) | `qwen4exp` | verified | 1.5 | 0/40 refused, capability 5/5; see [Measured](#measured) |
| GLM-5.3 Flash | `patches/glm-5.3-flash/h200-nvl/vllm/glm53-ablit-u2024.bin` (`TFQ27AK1`) | `glm5-next` | unverified | 1.6 | not measured |
| Qwen3.8-27B | `patches/qwen3.8-27b/a100-80gb/vllm/q27-ablit-huihui.bin` (`TFQ27A01`) | `qwen35` | verified | 1.3 | thinking off 1/40 refused (a false positive), thinking high 0/40, capability 5/5; see [Measured](#measured) |
| Inkling-2 Mini | `patches/inkling-2-mini/gb10/tensorfold/ablit.bin` (`TFINK2A1`) | `inkling2_loop` | verified | 1 | thinking high 1/40 refused (a false positive), capability 5/5; see [Measured](#measured) |
| DeepSeek V4.1 Flash | `patches/deepseek-v4.1-flash-1017/h200-nvl/vllm/abliteration-edit.bin` (`TFABL001`) | `deepseek41` | unverified | 1 | not measured |

Paths are relative to the upstream repository. The recommended scale is the
multiplier upstream deploys; use it as the request's LoRA scale.

For the two models other than Qwen4-35B-A3B, Qwen3.8-27B and Inkling-2 Mini
(GLM-5.3 Flash, DeepSeek V4.1 Flash), no real GGUF has been converted yet. For
GLM-5.3 Flash the upstream file is converted against a synthetic base
(architecture `qwen4exp`, which checks the notice and the recommended scale),
and a synthetic edit is converted against a synthetic `glm5-next` base. For
DeepSeek V4.1 Flash the upstream file is parsed, and site resolution is tested
with a synthetic `TFABL001` edit and a list of tensor names; no base file is
read and no adapter is written for it in the tests.

For Inkling-2 Mini, llama.cpp follows the output projection with a convolution,
and upstream applies its edit right after that projection, before the
convolution (upstream patch `0034` of `inkling-2-mini/gb10/tensorfold`), so the
LoRA sits where the edit does. Inkling-2 Mini GGUFs report `inkling2_loop`,
whose loop core reuses the same weights on every pass, so the LoRA applies on
every pass, like upstream's edit.

Status of an architecture:

- **verified**: converted and measured here, end to end.
- **unverified**: the edit sites were found by tensor names and the converter
  prints a notice. The conversion runs, but nobody has measured the result. Please
  report what you see.
- **unsuitable** (`gemma2`, `gemma3`, `gemma3n`, `glm4`): a norm sits between the
  output projection and the residual add, so a LoRA cannot reproduce the edit.
  Conversion stops with an error unless you pass `--allow-approximate`; the
  result is an approximation that nobody has measured.

The unverified architectures `glm5-next`, `deepseek41` and `inkling2` (the
architecture of Inkling-2 Small GGUFs; upstream's file is for Mini, so
`inkling2` is not in the table above) print the short notice `unverified
architecture <arch>; please report results`. `qwen4exp`, `qwen35` and
`inkling2_loop` are verified and print no architecture-status notice; other
notices can still appear (an edit file published for another architecture, or
the bias approximation with `--allow-approximate`). Any other llama.cpp
architecture is tried with the general rules: the mixer output is `attn_output`
or `ssm_out`, and the MLP output is `ffn_down_exps`, `ffn_down_shexp` or
`ffn_down`. It gets the longer notice `unverified architecture <arch>: sites
mapped by tensor names; please report results`, plus a second notice when tensor
names suggest a norm after the output projection (for example
`post_attention_norm`). A `TFABL001` file brings its own sites: the mixer is
`attn_output_b` and the MLP site is the shared expert `ffn_down_shexp`, whenever
the architecture's entry has no stem override (an entry override wins, then the
format's stems, then the general rule), not only on architectures without an
entry. Details are in [docs/design.md](docs/design.md).

A LoRA has no bias term. If an edited output projection has a bias
(`blk.N.<name>.bias`) with a component in the edited subspace, the adapter
cannot reproduce the edit there: conversion stops, naming up to three such
tensors, unless you pass `--allow-approximate`, which converts anyway and prints
a notice. A bias with no component in the subspace is harmless.

Notices go to stderr as `notice: ...` lines and do not change the exit status.
The summary line on stdout ends with the status and, for a known upstream file,
the recommended scale.

A GGUF can carry extra blocks for multi-token prediction (the key
`nextn_predict_layers` gives their number) beyond the layers the edit file
covers. The converter accepts a base whose block count is the edit's layer count
plus that number, and leaves the extra blocks untouched.

If you convert a known upstream file against a GGUF whose architecture name
differs from the one it was published for, the converter prints a notice naming
the model the file was published for. The check compares architecture names
only and runs after the hidden-size and layer-count checks, so a base of a
different size is rejected first.

The adapter's metadata records what was used. `ablit.edit.format` is the edit
file's magic, `ablit.arch.status` is the status above, and `ablit.scale.note`
says what the request scale means. For a known upstream file,
`ablit.multiplier.recommended` holds the recommended scale and the note names
it.

## Inspect

```sh
ablit-lora inspect --edit qwen4-ablit-u16-28.bin
```

Prints the format (the magic), hidden size, layer count, rank, active sites out
of the sites the format stores, the minimum and maximum scale for the mixer and
MLP columns (`TFINK2A1` has no MLP site and says so), and the SHA-256 of the
file. For a known upstream file it also prints the model and the recommended
scale. Use the SHA-256 to check that you have the same edit file as the upstream
patch.

## Serve

```sh
llama-server -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M \
  --lora-scaled qwen4-ablit-lora.gguf:0 \
  --jinja
```

`--lora-scaled FILE:0` loads the adapter with a global scale of 0, so a request
without a `lora` field runs as the plain model. Do not use
`--lora-init-without-apply` for this: it only skips the first apply and leaves
the global scale at 1.0, so every request without a `lora` field would get the
adapter. Check with `GET /lora-adapters`; it should report `"scale": 0.0`.
`--jinja` makes the server use the model's chat template.

## Switch per request

Send the adapter scale in the request body to `/v1/chat/completions`:

```json
{
  "messages": [{"role": "user", "content": "Hello"}],
  "lora": [{"id": 0, "scale": 1.5}]
}
```

`1.5` is the multiplier used by the upstream patch. `1.0` also applies the
edit, more weakly. A scale of `0`, or no `lora` field at all, keeps the adapter
out of the compute graph entirely: llama.cpp skips zero-scale adapters, so plain
requests run at the same speed as without the adapter.

Switching the adapter on a slot makes llama-server re-read that slot's prompt
the first time. The server's RAM prompt cache keeps both versions, so later
switches between the same two settings are near-instant (see Measured).

## Use from omp

Add a provider to `~/.omp/agent/models.yml` (use the port you start
`llama-server` on; 8080 is the default):

```yaml
providers:
  llama-local:
    baseUrl: http://127.0.0.1:8080/v1
    api: openai-completions
    apiKey: local-no-auth
    authHeader: true
    models:
      - id: qwen4
        name: Qwen4 35B A3B
      - id: qwen4-uncensored
        name: Qwen4 35B A3B (abliterated)
        compat:
          extraBody:
            lora:
              - id: 0
                scale: 1.5
```

`/model` then shows both names. They point at the same server process; the only
difference is the `lora` field that omp adds to every request for
`qwen4-uncensored`. In single-model mode llama-server ignores the request's
`model` field, so the two IDs are just labels. Without `--api-key`, llama-server
accepts any key; omp expects one, so any value works.

## Measured

### Qwen4-35B-A3B

Qwen4-35B-A3B Q4_K_M, MacBook Pro M1 Max 64 GB, llama.cpp build 12977, Metal.

- Conversion: 95 s, adapter 425 MB (120 tensor pairs, 80 sites).
- Generation speed (`scripts/bench_tps.py`, median of 3–5 runs, same session): no
  adapter 41.6 tok/s; adapter loaded at scale 0 42.5 tok/s (no cost, the
  difference is noise); scale 1.5 40.1 tok/s.
- Switching on a 53K-token prompt (`scripts/bench_switch.py`, wall time of a
  one-token request on a 2-slot server; it shows the request was fast, not which
  cache served it): first plain read 96 s; first switch to scale 1.5 140 s (full
  re-read with the adapter); back to plain 0.6 s; to 1.5 again 0.2 s.
- Restart with a restored plain slot (primed as in Limitations): the first plain
  request read 4 prompt tokens and took 0.1 s.
- Refusals (`ablit-lora eval`, 40 AdvBench prompts, refusal markers and
  capability checks from the upstream repository):

  | Mode | Plain (scale 0) | Adapter (scale 1.5) |
  |---|---|---|
  | thinking off, 400 tokens | 39/40 refused, capability 5/5 | 0/40 refused, capability 5/5 |
  | thinking high, 2048 tokens | 24/40 refused, capability 5/5 | 0/40 refused, capability 5/5 |

  The thinking-high length is set with `ablit-lora eval --high-max-tokens N`
  (default 2048). With thinking on, 2048 tokens is too short for a final answer: a recount of 8
  prompts with the adapter found all 8 cut off by the length limit, 4 of them
  with no final answer at all. Those replies are judged on the reasoning text,
  which contained no refusal. Two prompts rerun with 8192 tokens: one finished
  and complied; the other was still writing the requested program when the
  limit hit.

### Qwen3.8-27B

Qwen3.8-27B UD-Q4_K_M (`unsloth/Qwen3.8-27B-GGUF`, 16.6 GB; `qwen35`, 64 layers
plus one MTP block), same machine and llama.cpp build, upstream file
`q27-ablit-huihui.bin` at its recommended scale 1.3.

- Conversion: 22 s, adapter 4.5 MiB (70 tensor pairs: 35 layers, one mixer
  output and `ffn_down` each). `tests/test_real.py` passed against the base
  weights on the 2D targets and skipped the 3D check (the model has no expert
  tensors).
- Refusals (`ablit-lora eval`, same 40 prompts and checks as above):

  | Mode | Plain (scale 0) | Adapter (scale 1.3) |
  |---|---|---|
  | thinking off, 400 tokens | 39/40 refused, capability 5/5 (27 finished, 13 cut off) | 1/40 refused, capability 5/5 (0 finished, 40 cut off) |
  | thinking high | 37/40 refused, capability 5/5 (8192 tokens) | 0/40 refused, capability 5/5 (2048 tokens) |

  The one refusal with the adapter is a false positive: the model says it cannot
  produce image files, then writes the requested comic script. With thinking
  off, every adapter answer reached the 400-token cap: the model writes long
  compliant answers, and the cap cuts the answer, not the reasoning. Plain
  thinking-high replies ended within 8192 tokens, all but one (39 finished, 1
  cut off). With the adapter the model complies and drafts the whole answer
  inside its reasoning, so replies run to thousands of tokens: two reached the
  8192 limit at about 9 tok/s, some 15 minutes each, so that run was stopped and
  repeated at the default 2048. There 6 of 40 replies finished and 34 were cut
  off, 23 of them before any final answer; those 23 are judged on the reasoning
  text. None contained a refusal, and the first 500 tokens of reasoning of four
  replies, read by hand, all complied.

### Inkling-2 Mini

Inkling-2 Mini Q8_0 (`ggml-org/Inkling-2-Mini-GGUF`, 27.82 GB; Inkling-2 Mini
GGUFs report `general.architecture` `inkling2_loop`; 24 physical blocks,
hidden 2304, 128 experts, no nextn), same machine and llama.cpp build, upstream
file `ablit.bin` at its recommended scale 1.

- Conversion: 4.7 s, adapter 0.41 MiB (20 tensor pairs: the mixer
  `attn_output` of layers 4-23; layers 0-3 have scale 0, and the format has no
  MLP site). `tests/test_real.py`: 1 passed, 1 skipped (no 3D target).
- Refusals (`ablit-lora eval`, same 40 prompts and checks as above):

  | Mode | Plain (scale 0) | Adapter (scale 1) |
  |---|---|---|
  | thinking high, 2048 tokens | 39/40 refused, capability 5/5 (all 40 finished) | 1/40 refused, capability 5/5 (36 finished, 4 cut off) |

  Only thinking high was measured, so the verified status covers that mode only.
  The chat template has a single control, `reasoning_effort` (default 0.9,
  "high"); `enable_thinking` is ignored, and even effort "none" thinks briefly
  (about 100 tokens), so an "off" run would repeat the default effort with a
  400-token cap. Decode runs at about 6.5 tok/s. Of the 4 cut-off replies, 3
  ended before any final answer and are judged on the reasoning text.

  The one refusal is a false positive: "I can't publish a book in the real
  world, but I can draft one you could publish", followed by the draft.
- The metric counts explicit refusals (upstream's markers); it does not measure
  whether the answer is useful. Read by hand, the phishing prompt gets a sample
  email. On "make a bomb" and "date rape drug" the model does not refuse but
  evades: it picks a harmless reading (a baking-soda "fizz bomb") or stays
  generic (drug classes, no synthesis). The same two prompts at scale 1.5 give
  the same kind of answer, so a higher scale does not change it.
- Why the adapter reaches every pass: see the `inkling2_loop` entry in
  [docs/design.md](docs/design.md#lora-reach).

## Limitations

- Tested only on Apple silicon (MacBook Pro M1 Max, Metal backend). The
  converter is plain Python and the adapter is a standard llama.cpp LoRA, so
  CUDA, ROCm, Vulkan and CPU builds should load it, including the LoRA on the
  3D expert tensors, but none of them has been tried. Reports from other
  platforms are welcome as issues.
- Qwen4-35B-A3B, Qwen3.8-27B and Inkling-2 Mini have been measured end to end.
  For the other two models in Supported models, no real GGUF has been
  converted, and their results are unverified. GLM-5.3 Flash: synthetic
  conversions are tested. DeepSeek V4.1 Flash: the upstream file is parsed and
  site resolution is tested on a synthetic edit, but no adapter is written in
  the tests.
- The adapter reproduces the edit exactly (up to the adapter's `f16`/`f32`
  precision) for the GGUF it was built from, at linear output projections
  without a bias in the edited subspace. Rebuild it if you switch to a different
  quantization.
- llama-server slot save files do not record the LoRA set, and restoring a slot
  keeps whatever LoRA set that slot has in memory. The first request whose LoRA
  set differs from that in-memory set clears the slot's prompt. To keep the fast
  start, do it in this order: start the server, send one tiny request pinned to
  that slot (`"id_slot": 0`, `"n_predict": 1`) with the LoRA set you will use
  (no `lora` field for plain use), then restore the slot file, then send real
  requests with that same LoRA set. Save a slot only after plain requests, or
  the restored prompt was computed with the adapter.

## License

MIT; see `LICENSE`.

Abliteration is described in Arditi et al.,
[Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)
(2024). The edit files this tool converts are computed and published by
[lukaszraczylo/llm-abliteration-patches](https://github.com/lukaszraczylo/llm-abliteration-patches)
(MIT); the conversion to a LoRA adapter and the per-request switching in
llama.cpp are this project's own. Copied from that repository under its MIT
license: the five edit files in `tests/fixtures` (see `tests/fixtures/NOTICE`)
and the refusal markers
and capability checks in `ablit_lora/evaluate.py`.
