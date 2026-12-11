# Issue #93 progress — Prism Hadamard-latent (Ternary-Bonsai) support

Plan: see session plan; rules: pz stays dependency-free (llama.cpp only as scratchpad oracle), modular, reuse by reference.

## Stories
- As a user, I can load Ternary-Bonsai-2-2B Q2_0 (group-64, F32 ssm_alpha/beta, tied output) — check: loads, greedy tokens match reference.
- As a user, I can run Ternary-Bonsai-2.5-27B-Q2_0-mtp — check: "The capital of France is" -> Paris; prompt suite matches reference.
- As a maintainer, group-128 models are unchanged — check: golden output + A/B tok/s.

## Phases (done / next)
- [x] 0 housekeeping (branch pushed, oracle + 2B model fetched to scratchpad)
- [x] 1 g64 Q2_0 + F32 gates + nextn layer count + tied output
- [x] 2 hadamard module (+ test_hadamard)
- [x] 3 prism.hadamard.* metadata + loader
- [x] 4 forward wiring + embedding inverse + head
- [~] 5 verification: 2B greedy == reference (24 tok), 27B Paris + 3-prompt suite match; gcc+clang release/test/debug green, A/B recorded (no g128 regression, transform ~1-2%)
- [~] 6 docs (README, CHANGELOG, mistakes, decision-log done); PR + polite reply next/CHANGELOG/README/adapters

## Verify
make release CC=gcc && make test CC=gcc && make debug CC=gcc   # then CC=clang
./pz --model <gguf> --prompt "The capital of France is" --max-tokens 8 --temperature 0 --threads 4
