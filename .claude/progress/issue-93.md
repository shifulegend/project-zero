# Issue #93 progress — Prism Hadamard-latent (Ternary-Bonsai) support

Plan: see session plan; rules: pz stays dependency-free (llama.cpp only as scratchpad oracle), modular, reuse by reference.

## Stories
- As a user, I can load Ternary-Bonsai-2-2B Q2_0 (group-64, F32 ssm_alpha/beta, tied output) — check: loads, greedy tokens match reference.
- As a user, I can run Ternary-Bonsai-2.5-27B-Q2_0-mtp — check: "The capital of France is" -> Paris; prompt suite matches reference.
- As a maintainer, group-128 models are unchanged — check: golden output + A/B tok/s.

## Phases (done / next)
- [ ] 0 housekeeping (branch pushed, oracle + 2B model fetched to scratchpad)
- [ ] 1 g64 Q2_0 + F32 gates + nextn layer count + tied output
- [ ] 2 hadamard module (+ test_hadamard)
- [ ] 3 prism.hadamard.* metadata + loader
- [ ] 4 forward wiring + embedding inverse + head
- [ ] 5 verification on 2B then 27B, A/B
- [ ] 6 docs/CHANGELOG/README/adapters

## Verify
make release CC=gcc && make test CC=gcc && make debug CC=gcc   # then CC=clang
./pz --model <gguf> --prompt "The capital of France is" --max-tokens 8 --temperature 0 --threads 4
