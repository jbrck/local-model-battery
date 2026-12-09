# inkling-2-mini on Maya maya-ik2 v1.1.75 (Badger-001, RTX 3090 24GB)

Run: legs = all except `writing` (left off by JB). Thinking on (standard). Started 2026-11-23.

Facts the manifest stamp cannot carry:
- Engine: Project Maya maya-ik2, serve window 245760 (standard is 131072; legs still run at 131072 caps).
- KV cache: fp8 (IK2_KV=fp8), not the standard's q8_0. The plan's "16384 B/token of q8_0" is the planner's assumption.
- Weights UD-Q4_K_XL 16.42 GiB + dspark-Inkling-2-Mini-Q8_0 drafter + prompt lookup (--drafting auto). Spec decode on.
- Fit line "19.5 GB needed against 0.7 GB free, spills to RAM" is wrong: the 23.3 GB "in use" is Maya itself, resident while planning.
- Slots: stamp says 4, Maya serves its own batching. Cases run serially.
- tps is speculative-decode throughput. It compares only to other spec-decode runs, not single-stream llama.cpp.
- Maya bench (quiet GPU, 240K preset): decode median 204.8 tok/s (150-253), 63% draft acceptance, prompt 2.2k tok/s.
- ComfyUI container stopped for this run (JB approved).
- Judge unused (writing off).

## Math500 revised (2026-11-23, offline, no rerun)
- Official grader at run time: 214/500 (42.8%). This is the only number comparable with other runs on the old grader.
- Committed grader (bisoneer/local-model-battery 47b3b8c, inline-math extractor): 267/500 (53.4%).
- Tolerant offline rescore (not in repo): 478/500 (95.6%). Ceiling after hand-reading the 6 remaining misses: 484/500 (96.8%).
- Why: the prompt never asks for \boxed{}. The model answers in prose first. 7 cap hits and 9 Maya repetition stops count wrong in every row.
- Detail: inkling/maya/math500-rescore/ (README.md, csv, summary json).
