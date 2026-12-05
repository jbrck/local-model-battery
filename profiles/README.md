# Model profiles

One file per model. A profile is an override for a model that neither reader can
describe: not the GGUF header, and not a HuggingFace model directory. Even then
it only supplies the numbers those readers could not. The normal path is no
profile at all: point `scripts/plan_run.py` at the model with `--model-file` or
`--model-dir`, or let it read from a live endpoint, and the shape comes off the
model itself. Caps, thinking and seeds are not profile settings: they come from `standard.toml`.
The one exception is how a leg's runner behaves (below), which changes whether a run
finishes and never what it measures.

## Fields

Copy `example.toml` only when you actually need the override. Every number is
one you read off a source that knows the model, never one you derive from
another number.

| Field | What it is | Where it comes from |
|---|---|---|
| `id` | the name this run uses, defaults to the file stem | you |
| `weights_gb` | size of the weights on disk | `ls -l` the model file, divide bytes by 1073741824 |
| `weight_quant` | the quant label, for the record | the filename, e.g. `Q4_K_M` |
| `[model].n_layers` | transformer block count | the model's own published metadata |
| `[model].n_kv_heads` | KV heads (GQA) | the model's own published metadata; equal to `n_head` only when there is no GQA |
| `[model].head_dim` | attention head dimension | the model's own published metadata. Some architectures have a `head_dim` that differs from `n_embd / n_head`, so never derive it |
| `[model].kv_type` | KV cache type actually served | the serve command, `--cache-type-k`; defaults to `standard.toml`'s `serve.kv_k` |

`weights_gb` and the three shape numbers are required for a real fit answer. Leave them out
and the plan says so and hands the placement question to the engine.

## Leg settings: per model and per hardware

A `[leg.<id>]` table sets runner flags for one leg. Only `lcb` has any, and only the ones that
decide whether the run gets to finish:

| Setting | Flag it sets | Meaning |
|---|---|---|
| `no_guard` | `--no-guard` | do not abort on a stall or a run of no-code problems |
| `max_consecutive_failures` | `--max-consecutive-failures` | no-code or engine failures in a row before the guard stops |
| `stall_min` | `--stall-min` | minutes without an answer before the guard stops |
| `max_hours` | `--max-hours` | the guard's wall-clock budget |
| `workers` | `--workers` | sandboxed code-evaluation workers |
| `exec_timeout` | `--exec-timeout` | seconds one generated program may run |

`true` adds the bare flag, a number adds its value, `false` adds nothing. A table under
`[leg.lcb.hardware."<text>"]` applies when `<text>` appears in any GPU name (case ignored), and
its settings win over the model's. The longer key is applied last. An unknown setting, a string
value or a table on a leg with no settings fails the plan.

    [leg.lcb]
    stall_min = 30

    [leg.lcb.hardware."RTX 3080"]
    no_guard = true

The plan prints a `profile_args:lcb` row with the flags it added. The cap (114688) and the window
are not here: lowering them is a separate, labelled run.

## What the numbers do

The plan computes KV bytes per token, then the window that fits:

    kv_bytes_per_token = 2 * n_layers * n_kv_heads * head_dim * bits_per_element / 8

The `2` is keys and values. For a 27B q4_k_m with 64 layers, 8 KV heads, head_dim 128 and a
q8_0 cache:

    2 * 64 * 8 * 128 * 8 / 8 = 131072 bytes per token = 128 KiB

So 32768 tokens of context costs 4 GiB of VRAM. That is the number that decides whether a
model "barely fits" on a 24GB card, and therefore whether the window can stay at the
standard's 131072 or has to come down. When it comes down, every run on this box goes
off-standard and the manifest says so.

## The worked example

`example.toml` describes a 27B q4_k_m on a single 24GB card: about 16.4 GB of weights, a
q8_0 KV cache, and enough VRAM for a long window because the KV is quantised. A 40B q4_k_m
with the same shape numbers but a f16 cache does not fit the same way, which is exactly the
kind of thing the profile is for.
