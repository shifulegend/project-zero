# MTP speculative decoding for Qwen 3.5 / Ternary-Bonsai-2.5-27B-mtp

Status: designed, not implemented. Each phase is its own stacked PR (<400 lines).

## Stories
- As a user of the 27B model, I can decode faster, because an MTP draft token is verified
  together with the real one in a single weight pass (decode is memory-bound: 2.65 tok/s
  measured vs 6.0 ceiling).
- Acceptance: greedy output identical with and without MTP; tok/s up on the real 27B file.

## Facts (from the GGUF header)
- `qwen35.nextn_predict_layers = 1`; block `blk.64` is a full-attention block (attn_q/k/v/o,
  q/k norm, ffn gate/up/down, post_attention_norm) plus `nextn.eh_proj`, `nextn.enorm`,
  `nextn.hnorm`, `nextn.shared_head_norm`. It is Q4_0, not Q2_0/Prism.
- Draft step: `x = eh_proj(concat(enorm(embed(tok)), hnorm(h_prev)))`, run blk.64, apply
  shared_head_norm, then the main head, giving the draft token after the next.

## Prerequisite: a batched verify pass for hybrid models (none exists)
- `transformer_forward_multi_supported()` refuses Q2_0 and linear-attention models.
- Needed: batched Q2_0 matmul rows, batched Hadamard transform, batched GDN (conv + recurrent
  state advance sequentially per row inside one call), and snapshot/restore of the per-layer
  conv_state/recur_state when a draft token is rejected.

## Phases
1. Batched Q2_0 projections + Hadamard rows (test: equal to n single-row calls, bit exact).
2. Batched GDN with state snapshot/rollback (test: batch of n == n sequential steps).
3. `forward_multi` enabled for qwen35 hybrid models; golden: speculative verify == greedy.
4. Load blk.64 (Q4_0) and the draft step; `--mtp` flag, `pz config` schema, installer, docs.
5. A/B tok/s on the 27B; keep only if faster.
Verify: `make release/test/debug` gcc + clang, real-model greedy equality on 2B and 27B.
