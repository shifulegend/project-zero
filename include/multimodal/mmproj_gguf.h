#ifndef TN_MMPROJ_GGUF_H
#define TN_MMPROJ_GGUF_H

/*
 * mmproj_gguf.h — standard multimodal projector GGUF (llama.cpp `clip` files) loader.
 *
 * One mmproj GGUF carries both halves the engine otherwise reads from vision.bin and
 * projector.bin: the vision tower (`v.*` tensors) and the projector (`mm.*`). Every width, count
 * and epsilon comes from the file's `clip.*` metadata and every tensor is shape-checked against
 * it. Supported: a SigLIP / CLIP-style tower (LayerNorm with bias, biased attention, GELU
 * feed-forward, learned position table, no class token) with the `idefics3` projector (pixel
 * shuffle + one linear), e.g. SmolVLM. Any other projector type is refused by name.
 *
 * All weights are widened to F32 (F32, F16, BF16 and Q8_0 tensors load) into one owned arena,
 * and the patch-embedding kernel is permuted to the engine's (y, x, channel) patch layout.
 */

#include "core/error.h"
#include "multimodal/vision_weights_load.h"

/* 1 when the file at path starts with the GGUF magic. */
int mmproj_file_is_gguf(const char *path);

/**
 * Fills vm->cfg / vm->weights / vm->proj from a mmproj GGUF and marks both halves loaded.
 * vm must be zeroed. On failure nothing stays allocated and a reason is logged.
 */
TernaryError vision_model_load_mmproj(VisionModel *vm, const char *path);

/* Releases what vision_model_load_mmproj allocated (safe on a model that was not loaded so). */
void mmproj_gguf_free(VisionModel *vm);

#endif /* TN_MMPROJ_GGUF_H */
