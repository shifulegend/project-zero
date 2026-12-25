#ifndef TN_GEN_PARTS_H
#define TN_GEN_PARTS_H

/*
 * Chat templates written for vision models (Idefics3/SmolVLM, Qwen-VL, ...) read each message's
 * "content" as a list of typed parts ({"type":"text","text":...}, {"type":"image"}) instead of a
 * string; fed a string they render an empty turn. These helpers build that form from the plain
 * roles/contents the engine carries, and say whether a template needs it.
 */

/* 1 when `tmpl` reads typed content parts (it renders a probe string message to nothing), else 0.
 * Templates that never mention a part "type" are not probed. */
int gen_template_wants_parts(const char *tmpl);

/* The messages as a JSON array whose content is a list of parts. Message `image_at` (0-based, -1 =
 * none) starts with an {"type":"image"} part when `with_image_part` is set. Heap string, or NULL
 * on out of memory. */
char *gen_parts_messages_json(const char *const *roles, const char *const *contents, int n,
                              int image_at, int with_image_part);

#endif /* TN_GEN_PARTS_H */
