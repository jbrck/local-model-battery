---
name: local-battery-setup
description: Use when setting up or running the Local Model Battery v2 on any OpenAI-compatible endpoint. Walks the operator through every decision the plan surfaces.
---

# Local Model Battery v2 — setup and run

Repo: https://github.com/bisoneer/local-model-battery (branch `v2-portable-battery` until merged).

14 legs. One frozen standard, one profile per model, one result block per leg. The battery
answers two questions: what did this model score, and was that number taken under the same
conditions as every other number in the table.

The battery is portable because the standard lives in the repo and the profile describes the
model rather than the box. Anything a host cannot do the same way becomes a decision on the
sheet, and taking that decision stamps the run off-standard instead of quietly changing it.

## What varies, and what decides it

| Variable | Decided by | What it does to the test |
|---|---|---|
| `serve.ctx` (window) | the standard, unless the host cannot serve it | the window is the KV budget. Below the standard's 131072 the run is off-standard even when every leg still fits |
| cap per leg | `standard.toml` caps, clamped to `ctx - prompt_headroom` | at 1024, GPQA put 79 of 108 items on the ceiling; MMLU at 4096 emitted no letter for 77 of 500, and 16384 flipped 49 of them |
| thinking on/off | the leg's requirement, the endpoint's switch | thinking off costs MATH 7.8 points and GPQA 28.3 against the same model with it on |
| case timeout | pilot speed x cap, floor 600 s | a timeout below the cap's wall time is a hidden token cap: HA20 at 600 s was worth about 7200 tokens |
| slots | the standard (4) | slots split one KV budget. More slots means a smaller window or a smaller cache for the same VRAM |
| seed / temperature | the standard (42 / 0.0) | a different seed is a different run; nonzero temperature scores the same item differently twice |
| KV type, flash attention | the standard (q8_0, on) | q8_0 KV costs 131072 bytes per token per sequence; the kernel can move numerics |
| quant | the profile | two quants of one model are two entries, never one row |
| items file | the leg's `data` path, hashed into the manifest | 4096-capped MMLU and 16384-capped MMLU are the same items and different scores |
| a leg's interpreter | the leg's `interpreter` in `legs.toml` | a leg whose helpers come from an outside checkout cannot import under the orchestrator's own interpreter. The declared path must be absolute. Wrong path means the leg reports `not run` before its first item |
| judge model | `standard.toml [judge] model`, unless `--judge-model` overrides it | the judge is a comparability key: two runs only compare when the same model scored both. The judge endpoint stays the operator's, and an empty one means the endpoint the run itself uses |
| judge reasoning | `JUDGE_EXTRA_BODY` in `scripts/lib/judge.py`, and the endpoint's own policy | a thinking judge burns its whole 1200-token budget in the reasoning channel and returns no JSON at all, so nothing parses. `reasoning_effort: none` is what makes the score reachable, and an endpoint that refuses the flag gets asked once more without it. Which path scored the answer is recorded as `judge_path` |

## Step 0: the brief

```bash
python3 scripts/consult.py                                    # nothing serving yet
python3 scripts/consult.py --engine vllm                      # name the engine you intend to serve with
python3 scripts/consult.py --endpoint http://127.0.0.1:11434/v1 --model-file <path.gguf>
```

Eight sections: the host with the source of each fact, the model's shape and the `model-types.toml`
rows it matches, the engine, the fit call, the use cases and the variables, the judge candidates, the
smoke check, and the exact `run_battery.py` line. It decides nothing. Read it, then put these
questions to the operator.

1. **Which engine serves it.** The brief names the one that answered, or, with nothing up, lists the
   engines whose rows admit the model's weight format. `--engine ID` prints that row's serve and smoke
   instructions, which is also the path on a Mac: get MLX up with its row's direction, smoke it, then
   line the battery up against the endpoint like any other engine. Nothing in the brief reads the OS.
2. **Which use case.** `ranking`, `throughput`, `capability` or `daily-driver`. Each picks the legs,
   the cap, thinking and the repeats, and each carries what it must not be used to claim.
3. **The window.** Only a decision when the host cannot serve the standard's 131072. What changing it
   costs is in the table above.
4. **Thinking on or off.** On where the leg needs it. Off is cheaper, and off-standard.
5. **Which judge.** The brief lists the endpoint's models with everything under test removed. The
   judge is the operator's choice, and it is worth qualifying with `calibrate_judge.py` before a
   705-judgement run.

## Step 1: serve the model

Not the battery's job. Serve it however the box does, with the window you intend and a KV type
you can name. `--ctx` is what the engine reports at `/props`, not what you asked for: when it
offloads to RAM the engine picks the split itself and the window is an estimate.

```bash
curl -s http://localhost:11434/v1/models
```

`--model` must match an id the endpoint lists, and the endpoint must serve `chat/completions`.

## Step 2: a profile is an override, not a step

`plan_run.py` reads the model's shape from the model: a GGUF file with `--model-file`, a HuggingFace
directory with `--model-dir`, or the live endpoint. Write `profiles/<model>.toml` only for a model
that neither reader can describe, and only for the numbers they could not supply. Fields and their
sources: `profiles/README.md`. Never derive `head_dim` from `n_embd / n_head`: some architectures
differ, and the derivation was wrong by 4x on the first model it was tried on.

## Step 3: plan, and read the sheet

```bash
python3 scripts/plan_run.py --profile profiles/<model>.toml --model <served-id> \
  --endpoint http://127.0.0.1:11434/v1 --legs math500,mmlu      # --json for a machine copy
```

Four parts. Read them in this order.

**The fit line** says whether the model fits and where. `T1 gpu` is comfortable. `T2
fits_with_offload` means weights spill to RAM, the window is the engine's call, and the same
profile behaves differently on a box with more VRAM. `T3`/`T4` mean slow or will not run.

**Decisions that need you** are the ones this host forces. Each carries its options, what each
option costs, and the measured effect of getting it wrong — the numbers behind that come from
`variables.toml`, not from the planner's opinion:

- `ctx assumed 131072` — the profile has no shape, so the window is the engine's call. Serve,
  read `/props`, re-plan.
- `ctx here N` — the standard window does not fit (weights + KV at 131072 exceeds free VRAM).
  Either accept N and stamp the run off-standard, or move to a smaller quant, or move to a
  bigger card. Do not raise the cap to compensate: that is a different test. When `lcb` is the
  leg that needs the widest window, the row says so: below its 114688-token budget that leg
  stops at the context limit rather than scoring what its cap allows.
- `cap:<leg> N` — the leg's standard cap does not fit the window, so it drops to N. A capped leg
  reports cap hits, and a capped run is a floor rather than a result.
- `thinking` — the endpoint has no switch, the flag did not change the token count, or the
  weights do not fit the card. The last case is the one to think about: when the model spills
  to RAM, every reasoning token costs bandwidth as well as wall clock, so the sheet offers
  on (standard) against off (off-standard, cheaper cases). Thinking off on a leg that needs it
  costs points; thinking on where it is not needed costs wall clock and can still move the score.
- `prereq:<leg>` — an external harness or datum is absent, so the leg is skipped rather than
  scored zero. Skipped is visible in the manifest; zero is a lie.
- `interpreter:<leg>` — this leg runs under a different interpreter than the orchestrator, because
  its helpers import from an outside checkout. The row names the path and the cost of a wrong one:
  the leg reports `not run` at minute zero instead of scoring anything.

**Set by the standard here** is every remaining knob, with the conservative reading spelled out.
These are what make the number comparable. Change one and the stamp stops saying ON-STANDARD,
and the manifest keeps the list of what moved.

**Skipped** names the legs that will not run and why.

## Step 4: dry-run the wiring

```bash
python3 scripts/run_battery.py --profile profiles/<model>.toml --model <served-id> --dry-run
```

Same sheet, nothing started. Confirm cap, window and thinking per leg before committing hours.

## Step 5: run it

```bash
python3 scripts/run_battery.py --profile profiles/<model>.toml --model <served-id> \
  --out runs/<model> --judge-model <judge-id> --judge-endpoint <judge-url>
```

Legs run one at a time on purpose. One box serves one model, so overlapping legs fight for the
same GPU and make tps meaningless. The gate (`scripts/preflight.py`, run for you) re-checks the
endpoint, the host, the pilot and the data before the first leg; a blocking miss stops the run
and writes `PREFLIGHT.json` saying what failed.

Each leg gets a wall-clock limit projected from the pilot's measured speed. A leg that overruns
is stopped and recorded as `timeout` with whatever it had already written, never as a pass.
`--no-budget-kill` turns that off. `--resume` skips legs that already passed in the same
directory.

## Step 6: read the result

```
runs/<model>/NOTES.md             the run's own account of itself, stamp on the top line
runs/<model>/MANIFEST.json        standard md5, profile md5, config fingerprint, host, serve
runs/<model>/legs/*.result.json   one block per leg
runs/<model>/logs/*.log           each leg's own stdout
```

Three things decide whether a number belongs in the table:

1. **The stamp.** `ON-STANDARD v2` compares with every other on-standard run. `OFF-STANDARD v2:
   ctx 32768 vs 131072` compares with nothing except runs that moved the same variable the same
   way.
2. **The counters.** `cap_hits > 0` means the leg was truncated and the score is a floor.
   `runaway` means the model looped. `timeout_hits` means slow, not wrong. Any of the three needs
   a note next to the number.
3. **The hashes.** The manifest records the md5 of every items file, every harness and the
   standard itself. If a hash moved, the comparison is between two different tests.

## Polling a running battery

Tests started with `background=true, notify=true` report only on completion.

```
process_manage(action='poll', session_id='proc_XXXX')
```

`output_preview` shows partial output. If Hermes restarted mid-run, the process survives but the
preview is empty — it is still working. Use GPU utilisation as a liveness check.

**0% GPU while a leg should be generating means a stalled server, not a stuck leg.** With `-np 1`
the server queues later requests behind the first client, so one orphaned curl blocks the whole
leg while the leg process still looks alive. Restart the server, then send a fresh probe to
confirm the slot is free. Do not restart the leg.

## Reasoning models (thinking in `reasoning_content`, empty `content`)

Some fine-tunes (`Qwen3.8` with MTP, `Nemotron`, `Muse Glimmer`) put reasoning in a separate
field and produce empty `content` when the budget runs out mid-thought.

- **Detection:** `reasoning_content` present, `content` empty.
- **Fix: raise that leg's cap.** Size the cap from that leg's own measured reasoning: run a few
  dozen items, read `reasoning_len` and `completion_tokens` from the result file, set the cap
  above p100 reasoning plus answer headroom. Verify by counting rows whose `completion_tokens`
  sits exactly on the cap — a nonzero count means the score is still a floor. Reasoning length
  does not transfer between legs: an Instr v2 prompt may spend ~45 tokens where a GPQA item
  spends ~3200 characters.
- **Template-forced thinking.** With `--jinja` plus a template that defaults `enable_thinking` to
  true, no client flag reaches it. The `--no-think` switches and `BENCH_REASONING_EFFORT=none`
  are client-side and the template ignores them.
  - Per request: send `"chat_template_kwargs": {"enable_thinking": false}` in the body.
  - Per server: drop `--chat-template-file` and `--jinja` so the model's built-in template is used.
  - Detect: a 50-token request whose `reasoning_content` opens with meta-commentary and whose
    `content` is empty.
- **Switch-less models.** A template with no thinking variable at all drops the flag silently and
  the model thinks anyway. Flint-abliterated behaves this way: `--thinking off` reads off and the
  model reasons regardless. Budget for it.
- **Budget burn.** Even with no forced thinking, a native template may open with a short reasoning
  preamble. At 10-50 tokens the budget burns before the answer starts. A 50-token answer needs
  100-200 tokens of room. Correct model behaviour, not a hang.
- **Empty content loses pairwise.** A judge counts an empty output as a loss, so a model can beat
  another empty-output model and inflate its ELO. Report head-to-head draws honestly.

## Pointing the battery at this host's data

The frozen standard holds no machine paths. Four legs need data the repo does not
redistribute, and each has an env override, so a host that owns the data sets the variable
instead of editing the standard.

| Variable | Points at | Example value |
|---|---|---|
| `LCB_DATA` | `release_v6` lite jsonl, 175 problems | `/opt/lcb-data/test6.jsonl` (read in place, never copied into the repo) |
| `LCB_SRC` | LiveCodeBench checkout carrying `lcb_runner` | `/opt/lcb-src/LiveCodeBench` |
| `NLTK_DATA` | punkt/wordnet corpora the IFBench checkers need | `/opt/benchmark-venv/nltk_data` |
| `PATH` | `tool-eval-bench` (ifeval, toolbench) and `benchlocal-cli` (hermesagent20) | prepend the bin dir of whatever venv/install carries them |

None of these exist by default on any host, this one included. Before setting any of them,
find out what this host actually has rather than guessing a path:

    find / -xdev -iname 'lcb_runner*' 2>/dev/null
    find / -xdev -iname 'test6.jsonl' 2>/dev/null
    python3 -c "import nltk; print(nltk.data.path)" 2>/dev/null
    command -v tool-eval-bench benchlocal-cli

Nothing found means the leg is skipped, with a reason, not a crash. A fresh host with none of
this installed still runs the legs that need no external data or tool.

The LCB leg also needs an interpreter that can `import datasets`; this repo's own venv does
not carry it. If a separate venv on this host has it, point `LCB_PYTHON` at that venv's
`python3` (or declare `interpreter = "..."` on the leg's entry in `legs.toml` directly — a
relative path there is rejected when the catalog validates):

    export LCB_PYTHON=/path/to/that/venv/bin/python3
    export LCB_DATA=/path/to/test6.jsonl
    export LCB_SRC=/path/to/LiveCodeBench
    export NLTK_DATA=/path/to/nltk_data
    export PATH=/path/to/benchmark/venv/bin:$PATH

Ask the planner what this host will actually run before starting a 14-leg day. Every leg that
cannot run names its own reason:

    python3 scripts/plan_run.py --profile profiles/<name>.toml --no-probe --json | python3 -c "import json,sys; d=json.load(sys.stdin); print(len(d['legs']),'run,',len(d['skips']),'skipped'); [print('  skip', s['leg'], '-', s['reason']) for s in d['skips']]"

Run it once with nothing exported and once with the block above exported, and diff the skip
list — that diff is this host's real answer to "does setting these up help," not a number
copied from another machine. Writing is scored separately from the thirteen mechanical legs:
the standard pins its judge model (`nous-glm-5-3-flash`), so nothing needs exporting for the
judge model itself, but the leg only scores when that endpoint answers. The judge's key comes
from `--judge-api-key`, then `WRITING_JUDGE_API_KEY`, then the run's own `--api-key`. Without a
reachable judge it generates every answer and reports itself `not scored` with the reason, exit
0. Generation and scoring are separate steps, so a judge that was down costs a re-score, never a
regeneration. `--judge-model` still wins when you want a different judge; the plan sheet then
labels the source `(profile)` instead of `(standard)`.

## A leg that says in_repo is not a ported leg

`legs.toml`'s `implementation` field is a claim. Before trusting a leg or handing the file to someone as a pattern, confirm it is actually on the v2 contract:

```bash
for f in scripts/bench_*.py scripts/adapters/*.py; do
  printf "%-38s harness=%s result_block=%s\n" "$f" \
    "$(grep -c 'lib.harness\|from lib import harness' "$f")" \
    "$(grep -c 'RESULT_SUFFIX\|result.json' "$f")"
done
```

Zero on either line means a v1 script: it imports `scripts.lib.reporting`, parses its own flags and writes no result block. A run reaches it and fails late, which is the opposite of what the gate leg is for. Port it, or flip the flag to `port_pending` so the planner reports it as skipped instead.

Once every leg is on the contract, `scripts/lib/reporting.py` and `scripts/lib/model.chat_request` are dead. Delete them rather than leaving two result conventions in the tree.

## Gate scoping while legs are mid-port

Scope the report to the files you touched rather than reading it repo-wide, and group it into `file:line [method] reason` pairs first: the raw output lists each method once per gate, so an ungrouped read looks three times worse than it is.

The v1 scoring toolchain is deleted (`report_scores.py`, `validate_suite.py`, `score_writing.py`, `build_scoring_corpus.py`, `lib/reporting.py`) along with the test that only covered it. That is the pattern for whatever debt remains here: delete what nothing calls before writing a test to defend it, then split the too-complex methods and cover the error branches. Full order, report parser and the parallel worker brief: `quality-gauntlet` → `references/clearing-gate-debt.md`.

## The judge is the second model in the run

The writing leg is the only leg that needs another model to produce a number. Three things break it, and all three read like a model that cannot write.

- **The judge key.** The judge usually sits behind the same gateway as the run endpoint, so `--judge-api-key` falls back to `WRITING_JUDGE_API_KEY`, then to the run's own `--api-key`. It used to default to `not-needed`, which made every judgement a 401 while generation still passed.
- **The judge's reasoning.** A thinking judge spends the whole `JUDGE_MAX_TOKENS` budget (1200) in `reasoning_content` and returns an empty `content`, so no judgement ever parses. Measured on `nous-glm-5-3-flash`: 1200 reasoning tokens, `finish_reason=length`, empty content, zero scores, four calls out of four; with `reasoning_effort: "none"` the same call returns 279 tokens of JSON in 1.9 s. `judge.score_answer` sends that body, and an endpoint that refuses to turn reasoning off is asked once more without it: that alias refused 6 calls out of 6 with a 400 saying reasoning is mandatory, while the identical call carrying no `reasoning_effort` returned 200. Which path scored the answer is recorded as `judge_path` (`reasoning_off`, `reasoning_on`, `no_call`), and the reasoning channel is read only on the `reasoning_on` path, where the judgement exists nowhere else. `nous-gpt-oss-120b` fails the same way, and `thinking: {"type": "disabled"}` is ignored. Qualify a new judge with `scripts/calibrate_judge.py --endpoint URL --api-key KEY [--judge-model NAME]` before a 705-judgement run: it sends four answers of known quality through the real judge path and prints each score, the spread, and a `discriminates` verdict. Against the pinned default it returned spread 7.0.
- **A judge that parses nothing.** `judge_scored: 0` beside `mean_score: 0.0` reads in the manifest like a bad writer. The leg now reports `not scored`, names the judge and the failure count, and quotes the first `judge_error`. Zero parsed judgements is no score, not a low one.

Judge quality on this stack, on the XP-001 task with a deliberately bad and a deliberately good answer, two calls each: bad 2.83 twice (Hook 1, below the 2 anchor), good 8.67 and 8.00. It separates the two hard, repeats exactly on the bad answer, and moves ±0.7 on the good one at temperature 0, so treat about 0.7 of the mean as the writing column's noise floor before reading a gap between two models.

## Pitfalls

- **One leg at a time.** Never two on the same GPU. Contention corrupts both numbers.
- **Never change the test between models.** Tasks, scoring, judge, output format are fixed. Caps,
  thinking mode and seeds come from the standard; the profile changes nothing about the test.
- **`n_ctx` is not the truncation knob.** The window covers prompt plus generation; the cap limits
  the response. A leg configured to generate more than the window can hold gets cut at the window
  silently, which is why the planner clamps caps to `ctx - prompt_headroom`. LCB's 114688 cap
  needs a `-c` that large to be real.
- **Flash attention.** Some architectures lose 10x speed with `-fa on`. The standard serves it on;
  when a leg is 10x slow for no other reason, that is the knob to report, not to quietly change.
- **VRAM.** A 30B Q4 (~20 GB) fits 24 GB. Two servers or two harnesses at once OOM.
- **Prose scoring is pairwise ELO in four digits.** Never absolute 1-10. `prose_elo.py` is blocked
  (exits with an error by design) — use `prose_elo_pairwise.py`, or merge new outputs with
  `prose_elo_finalize.py`. Never start references at 1500: that erases the established ranking.
- **ELO from merged data.** Head-to-head wins against a weak opponent inflate a number. Check raw
  draws first, and say "N draws out of N tasks", never "N/N".
- **`not run` is not `fail`.** A leg stopped by its own setup — missing data, an interpreter without
  the dependencies — reports `not run` with the reason in the block. Nothing ran, so the model must
  not wear it. The manifest prints `reason` for those legs, so put the cause there, not only in the
  leg's log.
- **Never kill a running leg because of a remark.** "That looks slow" is not a stop command. If the
  operator wants it stopped they will say so; ask when unsure.
- **HermesAgent-20 gets a 403 from an engine that checks the Host header.** The pack runs in
  Docker and reaches the host at the bridge address (`172.17.0.1`). TensorFold refuses any Host it
  was not told about, so the leg cannot reach the model and records `not run`. Serve with
  `--allowed-host 172.17.0.1` and set `HERMESAGENT20_ENDPOINT=http://172.17.0.1:<port>/v1`, or put
  `scripts/tools/endpoint_bridge.py` in front of an engine that listens on loopback only. Probe the
  bridge address with `curl` before the leg; a 403 there is this problem.
- **LiveCodeBench: a guard abort is not a score.** The leg stops early when the guard sees a stall
  or a run of failures, and a model that loops on hard problems trips it after a handful (FITQ
  stopped at 7 of 175). The partial result is invalid. Set `no_guard = true` under `[leg.lcb]` in the model's
  profile (or, for a run already aborted, call `scripts/adapters/lcb.py --no-guard`; it resumes from the
  partial jsonl) and report the no-code count next to the score: a model that hits the cap with no
  code on about 4 problems in 10 is the model, not the harness. Maya's run did the same (84 of 175
  at the cap), and probing the worst problem at temperature 0.0 and 0.7 shows the loop is not a
  sampling setting (`scripts/tools/probe_lcb_problem.py` runs that probe). Plan for 3 to 7 hours on a fast engine.
- **MATH-500 saved before the tolerant grader is low for any model that answers in prose.** Run
  `scripts/tools/regrade_math500.py RUN_DIR` and publish the regrade with the strict number beside
  it. Spot check 40 of the last-line passes against the gold answer before quoting it.
- **sympy on a new Python.** Python 3.14 has no sympy wheels: use a 3.10-3.12 venv, or
  `pip install --no-binary sympy sympy`.
- **`PYTHONPATH=` isolation** before benchmarks on a host with more than one Python on `PATH`,
  to keep an unrelated venv out of the harness's imports.

## Checks before calling a run done

```bash
python3 -m unittest discover -s tests -t .
python3 scripts/check_catalogs.py
PATH=<path-to-quality-gauntlet>/venvs/quality-gauntlet/bin:$PATH \
  python3 <path-to-quality-gauntlet>/scripts/gauntlet.py \
  --src-dir scripts --test-dir tests
```

Exit 0 on the third is the bar for a commit in this repo: coverage ≥ 80%, CRAP ≤ 8 and complexity ≤ 15 per method, with no baseline or exclusion list.

Run `check_catalogs.py` after any edit to `standard.toml`, `legs.toml` or `variables.toml`: it
refuses a catalog that names a variable no leg consumes, or a leg whose cap cannot be resolved.
