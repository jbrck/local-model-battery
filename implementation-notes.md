# Design notes

Why the battery is built the way it is. Read this before you change the catalogs, the
planner, the orchestrator or the judge. Each section states the decision, then the failure
that justified it.

## Catalogs

Three flat TOML files at the repo root, loaded with stdlib `tomllib`:

| File | Holds |
|---|---|
| `standard.toml` | Frozen caps, limits, seeds, context, budgets, dataset hashes, the judge pin |
| `legs.toml` | The leg catalog, in run order |
| `variables.toml` | Every knob, with its measured effect and source |

Three more tables feed the consult brief, alongside `variables.toml`: `engines.toml`,
`model-types.toml` and `use-cases.toml`.

- **One frozen number per leg.** Item counts and budget floors live in `standard.toml` only.
  `legs.toml` does not restate them. The loader joins them by leg id. Restating counts in two
  files invited the drift that already happened between two hosts' result sets.
- **Comparability keys resolve.** A key on a leg must map to a `stamp_key` on some variable, or
  `check_catalogs.py` fails. That check caught five real gaps. The cost: adding a leg can fail
  the build until its variable entry exists.
- **Data identity in one place.** Bundled dataset hashes and external pins (such as
  `lcb_data.sha256_16`) both live under `[data]` in `standard.toml`.
- **Short hashes.** Datasets carry `sha256_16` (the first 16 hex digits). 64 bits is plenty to
  detect a swapped file. It is not a security control.
- **Python 3.11+.** `scripts/lib/config.py` uses `tomllib`. A hand-rolled TOML parser is a
  liability.
- **Loaders stay importable and CLI-free.** `scripts/check_catalogs.py` is the single
  validation entry point. That keeps the path bootstrap out of library modules.
- **Two legs, not one.** MATH-500 and HumanEval+ are separate legs. They score differently
  (sympy equivalence against executed test suites) and belong in different columns.
- **Third-party harnesses are wrapped, not ported.** LiveCodeBench and HermesAgent-20 run behind
  a version pin and a prerequisite check. Reimplementing their executors would take weeks and
  produce numbers that no longer compare with the published ones.

### Variable classes

`variables.toml` has 26 entries in three classes. The class says what a tool may do with the knob.

| Class | Meaning | Rule |
|---|---|---|
| `M` measurement | Moves the number | Must match across a table. A deviation gets stamped. |
| `C` capacity | Moves speed and runnability | Logged per host. |
| `D` dependency | Missing means the leg is skipped | The skip carries a reason. |

A battery that cannot say which of its own knobs is load-bearing publishes incomparable rows.

### Open decisions carry their measured cost

Every decision that needs the operator prints the measured effect from `variables.toml` next to
it. The sheet says what choosing differently costs. Rows the standard owns stay quiet, so the two
or three that matter are not buried.

- `thinking` becomes an operator question when the weights do not fit the card. On is the
  standard. Off is a different measurement. Spilled weights pay RAM bandwidth for every
  reasoning token.
- A window below lcb's budget names lcb and says what breaks: under 114688 plus headroom, the
  leg stops at the context limit and does not score what its cap allows.

## One request at a time

The tests are daisy-chained, never parallel. A local box serves one model. Two legs or two
requests in flight fight for the same GPU, and tokens per second stops meaning anything. Run
rankings partly rest on that number.

The rule is held by construction, not by a lock:

- No threads, no asyncio, no multiprocessing under `scripts/`.
- `run_all` is a `for` loop over the planned legs.
- `harness.ask` is one blocking POST.
- The LCB generation phase is a `for` loop of single requests.

Adding `concurrent.futures` anywhere would break every tps number the battery has produced.

Two settings read like parallelism and are not:

- `limits.lcb_workers` goes to `num_process_evaluate`, lcb_runner's sandboxed code execution. It
  runs generated code against the test cases and never touches the model.
- `serve.slots` is capacity, not concurrency. With unified KV, one request at a time still sees
  the whole window.

## Run lifecycle

- **Detach.** `--detach` re-executes the run with `subprocess.Popen(..., start_new_session=True)`,
  appends stdout and stderr to `results/<run>/run.log`, writes `run.pid` and exits without
  polling. `start_new_session` is the `setsid` syscall without needing the binary or shell quoting.
- **Status.** `--status` reads the run directory and cross-checks the pid. The pid file records
  the pid and the run directory together. A bare pid cannot tell a running battery from a
  recycled pid, and the second one reads as a hang. Liveness is `os.kill(pid, 0)`. Nothing is
  ever signalled.
- **Resume.** Every benchmark writes each case to `legs/cases/` as it scores it. An interrupted
  leg resumes instead of restarting.
- **The run directory.** `MANIFEST.json`, `run-plan.json`, `legs/*.result.json`, `logs/*.log` and
  `NOTES.md`. There is no `run.json`. Anything that reads one reports every run as empty.
- **Report.** `scripts/report.py <run>` writes `report.md` and `report.json` from those files.

### A leg that never ran is not "not comparable"

`_comparability` in `scripts/lib/report.py` skipped rows with status `NO_RESULT_STATUS`
(`"no result"`: no result file at all). A leg whose block said `"not run"` fell through and was
compared against the plan. It recorded no `thinking` value, so the report printed
`not comparable: lcb ran at thinking ; the plan set on`. Nothing recorded is not the same claim
as nothing comparable. Both statuses are skipped now.

## Interpreters

The LCB leg imports `lcb_runner` from a checkout named by `--src`, and that package needs
`datasets`, which the repo's own venv does not carry. Launching every leg with `sys.executable`
meant the leg died with `ModuleNotFoundError` before its first request.

The catalog names a variable and a capability, never a path:

```toml
interpreter_env = "LCB_PYTHON"
interpreter_imports = ["datasets"]
```

`resolve_interpreter` resolves in order and stamps which source won:

1. `LCB_PYTHON` in the environment
2. `interpreters.LCB_PYTHON` in `standard.toml`
3. A legacy absolute `interpreter` on the leg
4. `sys.executable`

- `legs.validate_legs` rejects a relative interpreter, because the orchestrator runs legs from its
  own working directory.
- The plan emits an `interpreter:<leg>` row only when the resolved path is not the
  orchestrator's own, and names the source.
- The capability check imports `interpreter_imports` under the resolved interpreter. A path that
  cannot carry the leg marks it `not run` at plan time, not hours in.
- A wrong interpreter at run time writes status `not run` with the interpreter named in `reason`
  and `wrong_interpreter`. A traceback would read like a model failure, and nothing about that
  run is the model's fault.
- `adapters/lcb.py` raises `CheckoutImportError` instead of letting a bare `ImportError`
  escape. Its tests use a fake checkout (five small modules), not a skip, so the import, the
  prompt call, the extraction fallback and the cwd restore all run in CI.

Two lessons:

- A leg that shells out to another venv's tool is fine. A leg that **imports** from another venv
  has to run under that venv.
- A capability check is only worth having when it checks what the interpreter supplies. The
  interpreter has to supply `datasets`. `lcb_runner` comes from the checkout the leg puts on
  `sys.path` itself, so checking it proves nothing.

## The judge

The writing leg scores with the judge pinned in `standard.toml [judge] model`. The judge is a
comparability key, so it cannot be a per-run guess.

- The endpoint stays the operator's. Empty means the endpoint the run itself uses.
- `--judge-model` still wins over the pin.
- The plan sheet names the layer that set the judge: `(standard)` or `(profile)`.
- The key resolves `--judge-api-key`, then `WRITING_JUDGE_API_KEY`, then the run's `--api-key`,
  then `not-needed`. The judge normally shares the run's gateway.

### Failure modes a first run hit

As first wired, the leg scored nothing and every sign of that was quiet:

1. **No key.** `run_battery.py` forwarded the judge model and endpoint but not the key. Behind a
   gateway that requires one, every judgement was a 401. Generation is a separate step, so the leg
   still wrote its answers and still passed.
2. **Reasoning swallowed the budget.** The judge model spent its whole `JUDGE_MAX_TOKENS` in
   `reasoning_content` and returned empty `content` with `finish_reason=length`.
   `score_answer` had been handing that monologue to the JSON parser. Nothing parsed. The result
   was `judge_scored=0` with status `pass` and `mean_score: 0.0`: a passing zero, the worst way
   to present a broken measurement.
3. **The switch is the endpoint's call.** The fix sent `reasoning_effort: "none"`. Later, a
   gateway refused it with a 400 saying reasoning is mandatory. Six calls out of six failed,
   while the same call without the parameter returned 200 three times out of three.

What holds now:

- `_ask_judge` sends the switch. On exactly that refusal (a non-ok response whose error text
  names reasoning), it asks once more without it. Any other failure is a real failure and is
  not retried.
- Each score carries `judge_path`: `reasoning_off`, `reasoning_on` or `no_call`. A judge that
  reasoned and one that did not are not the same instrument.
- The reasoning channel is read only on the `reasoning_on` path. A suppressed call that returns
  empty spent its budget, and that is an error.
- `unscored_judge` rewrites the block when `judge_scored` is 0: status `not scored`, the judge
  named, the error count and the first error quoted.
- `_why_no_score` names the three causes in the order they happen: transport failure,
  reasoning-only reply, unparseable prose. When a leg fails for a reason that is not the model,
  the block has to say so.

### Calibration

`scripts/calibrate_judge.py` scores four answers of known quality (good, bad, truncated, empty)
through the real `judge.score_answer` path, once, serially.

- Verdict: spread of at least 3.0 **and** good outscores bad is `discriminates`.
- A judge error or an inverted ordering fails loudly with exit 1.
- The JSON record is the `judge_calibration` stamp.
- Tests inject the scoring function, so none touch the network. One subprocess test proves an
  unreachable judge is reported, not passed.

It caught the 400 above, and only because the answers' quality is known by construction: a judge
that scored none of them cannot come out `discriminates`. Against the same endpoint it later
returned spread 7.0: good 8.0, bad 2.0, truncated 5.0, empty 1.0 (the floor, taken without a
call).

## The consult brief

`scripts/consult.py` renders eight sections:

1. Host, with sources
2. Model shape, with its source, and the model types matched against `model-types.toml`
3. Engine
4. Fit call
5. Use cases and variables, with consequences
6. Judge candidates
7. Smoke check
8. The exact `run_battery.py` lineup, with `--detach` and `--status`

Nothing is decided for the user. `--legs` and `--judge-model` stay placeholders until named.

- **Tables are read by id** (`load_knowledge`, `rows_by_id`, `engine_row`). A missing table or
  row raises `MissingKnowledge`, and the CLI exits 2 naming the ids that exist. No section
  renders silently empty.
- **No endpoint.** Section 3 prints the chosen row's `serve` and `smoke` (`--engine ID`), or lists
  the engines that could serve the file and asks the user to pick. The OS is never consulted.
  MLX needed no special case. Section 7 becomes the setup checklist and section 8 is withheld
  with the reason.
- **No hosts in the brief.** Section 5 quotes a variable's `what_it_changes` and `decision_rule`,
  not its `effect` rows. The effects carry measured numbers tied to specific hosts. The brief
  names no host, data or person.
- **Engine facts** come from `scripts/lib/engine_facts.py`, imported inside a
  `try/except ImportError`. Stub tests inject a duck-typed stand-in, never the real probe.
- **Judge candidates** are the endpoint's `/v1/models` list minus everything under test, fetched
  through the battery's own `get_json`. The pinned default is named even when the endpoint does
  not serve it.
- **Regex trap.** `iq?\d` requires a literal leading `i`, because `?` binds to `q`. The quant-tag
  pattern must be `i?q\d(?:_[a-z0-9]+)*` to match both `Q4_K_M` and `IQ3_XXS`.

Two corrections came from running the brief against a live endpoint, which is the argument for
doing that before calling it finished. Every defect below was invisible against a stub.

- **A reachable engine that is not llama.cpp printed four 404s.** `openai-compatible` identified
  itself from `/v1/models` and then listed the props, version, health and show probes as errors.
  They are endpoints that engine does not serve. Once the engine is known, the brief says how many
  probes went unanswered and stops. While it is unknown, every error prints, because then they are
  the reason.
- **`openai-compatible` had no row.** It is a real outcome (an OpenAI-shaped `/v1/models` answered
  and nothing identified the software behind it). `engines.toml` now carries the row: unknown
  window, unknown cache behavior, a cap and window the run could not verify, comparable only to
  itself on that endpoint. `proxy` keeps its meaning: a router with a real engine behind it.

## Tests and the quality gate

- **Endpoint guard.** The harness default endpoint is overridable with `BATTERY_DEFAULT_ENDPOINT`.
  `tests/__init__.py` forces it to a dead port, so a leg test that forgets `--endpoint` fails
  instantly and never calls whatever is listening on the operator's machine. One test had been
  passing that way against a live server. The override is forced, not `setdefault`, because an
  ambient export winning is the one case the guard exists to catch.
- **Use `-t .`.** `unittest discover -s tests -t .` loads the tests as a package, which is what
  makes `tests/__init__.py` run. Without it a fresh clone showed three failures that read like a
  code regression, with nothing in the failure text about import order. The package now rebinds
  the already-imported `scripts.lib.harness`, and `test_endpoint_guard.py` imports the package
  first, so `-t .` is the right command but no longer the difference between green and red. A
  setup script that ends in a red suite is worse than none.
- **Delete before testing.** Deleting what nothing calls beats testing it. Removing the v1
  scoring toolchain (`report_scores.py`, `validate_suite.py`, `score_writing.py`,
  `build_scoring_corpus.py`, `lib/reporting.py` and its test) cleared 31 of 51 gate failures at once.
  The v2 writing leg generates with `bench_writing_generate.py` and scores through `lib/judge.py`.
- **Gate tooling.** `requirements-dev.txt` declares `radon`, `pytest` and `pytest-cov`, so the
  repo's own venv can run both halves of the gate, sympy included. The gate runs pytest with
  `sys.executable`. From the tool venv, every test module that imports a repo dependency skips at
  collection, and its functions score 0% coverage.
- **A gate can pass having checked nothing.** Two faults made `--changed` runs vacuous:
  - `git diff --name-only HEAD` run from `scripts/` returned repo-root paths, which got prefixed a
    second time and resolved to nothing. The gate reported `passed: true` with
    `total_methods: 0`. The diff calls now pass `--relative`, and a run with no files to check says
    so on stderr.
  - Coverage matching keyed on basename. `scripts/report.py` and `scripts/lib/report.py` share one,
    so library functions were scored against the CLI's coverage. A matcher that guesses silently
    stops being a gate. It now prefers the longest shared tail and refuses an ambiguous basename.
- **CRAP floor.** CRAP cannot go below the function's complexity. Passing at a threshold of 8
  means complexity ≤ 7, so over-limit functions get split.
- **Dead constants.** `COMPARABLE_KEYS` and `FAILED_STATUSES` were both dead in `report.py`. The
  first is now the tuple `_leg_findings` iterates. The second was deleted: `run_battery.py` holds
  the one in use.

## Run lessons: Inkling 2 Mini FITQ (2026-12-03)

- **HermesAgent-20 never ran on the first attempt.** The engine answered HTTP 403 to the Docker
  bridge's Host header. The cause was the engine's host allow-list, not the harness. Relaunching
  the server with `--allowed-host 172.17.0.1` fixed it, and the leg then scored 15/20 with no cap
  hits.
- **LiveCodeBench stopped at 7 of 175.** The guard fired after 6 of 7 problems hit the 114,688
  token cap with no code. A probe of problem 3674 at temperature 0.0 and at 0.7 (top-k 20) showed
  no finish inside 40,000 tokens, so sampling was not the cause. The other model's run hit the cap
  on the same problem, with 84 cap hits in 175 on its final run. It is not model-specific. The fix
  is operational: `--no-guard`.
- **MATH-500 scored 47.8% as run.** The prompt asks for no format, and the strict grader scored
  the format. `regrade_math500.py` gives 465/500 = 93.0%. A seeded 40-item check of the 218
  last-line passes matched the gold answer by value in all 40.

## Known gaps

- The `nltk_data` prerequisite check probes the interpreter that runs the planner, not the IFBench
  verifier interpreter (`--ifbench-python`). With `NLTK_DATA` set and the benchmark venv on `PATH`,
  the planner can still report "the nltk module is not installed". The fix is to run the probe
  through the verifier interpreter and have the planner pass `--ifbench-python`.
