# MTP speculative decoding for Qwen 3.5 / Ternary-Bonsai-2.5-27B-mtp

Status: phases 1-3 done (PR #110 and branch claude/issue-93-q35-batched-
  forward); phase 4 next. Each phase is its own stacked PR (<400 lines).

## Stories
- As a user of the 27B model, I can decode faster, because an MTP draft token is
  verified
  together with the real one in a single weight pass (decode is memory-bound:
  2.65 tok/s
  measured vs 6.0 ceiling).
- Acceptance: greedy output identical with and without MTP; tok/s up on the real
  27B file.

## Facts (from the GGUF header)
- `qwen35.nextn_predict_layers = 1`; block `blk.64` is a full-attention block
  (attn_q/k/v/o,
  q/k norm, ffn gate/up/down, post_attention_norm) plus `nextn.eh_proj`,
  `nextn.enorm`,
  `nextn.hnorm`, `nextn.shared_head_norm`. It is Q4_0, not Q2_0/Prism.
- Draft step: `x = eh_proj(concat(enorm(embed(tok)), hnorm(h_prev)))`, run
  blk.64, apply
  shared_head_norm, then the main head, giving the draft token after the next.

## Prerequisite: a batched verify pass for hybrid models (none exists)
- `transformer_forward_multi_supported()` refuses Q2_0 and linear-attention
  models.
- Needed: batched Q2_0 matmul rows, batched Hadamard transform, batched GDN
  (conv + recurrent
  state advance sequentially per row inside one call), and snapshot/restore of
  the per-layer
  conv_state/recur_state when a draft token is rejected.

## Phases
1. Batched Q2_0 projections + Hadamard rows (test: equal to n single-row calls,
  bit exact).
2. Batched GDN with state snapshot/rollback (test: batch of n == n sequential
  steps).
3. `forward_multi` enabled for qwen35 hybrid models; golden: speculative verify
  == greedy.
4. Load blk.64 (Q4_0) and the draft step; `--mtp` flag, `pz config` schema,
  installer, docs.
5. A/B tok/s on the 27B; keep only if faster.
Verify: `make release/test/debug` gcc + clang, real-model greedy equality on 2B
  and 27B.

## Done so far
- Phase 1: `parallel_matmul_q2_0_rows` (PR #110), 1.7x at 4 rows, bit-exact vs
  single-row calls.
- Phases 2-3: dense batch dispatch uses the rows kernel;
  `qwen35_attention_forward_batch` runs the
  state-carrying stages row by row; Prism sites per row in the FFN and head;
  `transformer_forward_batch` accepts Q2_0 hybrids. Real 2B: batched logits
  equal sequential
  logits exactly for splits 5, 3+2 and 1x5 (`tests/test_q35_batch.c`, env
  PZ_TEST_Q35_MODEL).

## MTP draft step (source: PrismML llama.cpp `src/models/qwen35.cpp`, graph_mtp)
Inputs: token `tok` just sampled, `h_prev` = output_norm(x) of the previous
  position, position `pos`.
1. `cur = eh_proj * concat(enorm(embed(tok)), hnorm(h_prev))`; embed first, with
  the Prism inverse
   transform; eh_proj maps 2*dim to dim.
2. A standard full-attention layer on `cur`: attn_norm, q (with gate half), k,
  v, q/k norm, partial
   NEOX rope at `pos`, KV store in the block's own cache, attention, sigmoid
   gate, attn_output,
   residual, post_attention_norm, SwiGLU FFN, residual.
3. `shared_head_norm` (falls back to output_norm), then the main head
  (output.weight with the Prism
   head site) gives the draft logits. `nextn.draft_head` is absent in the 27B
   file.
Open: whether blk.64 (Q4_0) is Prism-folded; decide by the draft acceptance rate
  on the 27B.

## Remaining
4a. Load blk.64: dequantise Q4_0 to F16 at load (about 850 MB) and reuse
  `parallel_matmul_f16`; one
    extra q35 KV layer slot (the layer-kind test must accept index n_layers).
4b. Draft step and speculative loop: snapshot conv/recur state of all linear
  layers before a verify
    batch (27B about 150 MB, roughly 4% of a step); restore and replay the
    accepted prefix on reject.
4c. `--mtp` flag: args, `pz config` schema, installer check, README, CHANGELOG,
  `/v1/config`.
5. 27B A/B: identical greedy output with and without `--mtp`, tok/s up.
