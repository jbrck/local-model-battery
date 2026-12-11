# inkling-2-mini on Project Maya maya-ik2 v1.1.75 (RTX 3090 24GB)

Run started 2026-11-23. Legs: all except `writing` (left off, so the judge is unused). Thinking on (standard).

Facts the manifest stamp cannot carry:

- **Engine and window.** Project Maya maya-ik2, serve window 245760. The standard is 131072, and the legs still run at 131072 caps.
- **KV cache.** fp8 (`IK2_KV=fp8`), not the standard's q8_0. The plan's "16384 B/token of q8_0" is the planner's assumption.
- **Weights and drafting.** UD-Q4_K_XL (16.42 GiB), the dspark-Inkling-2-Mini-Q8_0 drafter and prompt lookup (`--drafting auto`). Speculative decoding is on.
- **Fit line is wrong.** "19.5 GB needed against 0.7 GB free, spills to RAM" is false. The 23.3 GB "in use" is Maya itself, resident while planning.
- **Slots.** The stamp says 4. Maya does its own batching, and cases run serially.
- **tps** is speculative-decode throughput. It compares only to other speculative-decode runs, not to single-stream llama.cpp.
- **Maya's own bench** (quiet GPU, 240K preset): decode median 204.8 tok/s (range 150-253), 63% draft acceptance, prompt 2.2k tok/s.
- **Other GPU users.** The ComfyUI container was stopped for this run.

## MATH-500 revised (2026-11-23, offline, no rerun)

| Grader | Score | Note |
|---|---|---|
| Official, at run time | 214/500 (42.8%) | The only number comparable with other runs on the old grader |
| Committed, inline-math extractor (`47b3b8c`) | 267/500 (53.4%) | |
| Tolerant offline rescore (not in repo) | 478/500 (95.6%) | Ceiling after hand-reading the 6 remaining misses: 484/500 (96.8%) |

Why the gap: the prompt never asks for `\boxed{}`, so the model answers in prose first. 7 cap hits
and 9 Maya repetition stops count wrong in every row.

Detail: `inkling/maya/math500-rescore/` (README.md, csv, summary json).
