#include "agent/tool_interceptor.h"

#include <stdio.h>
#include <string.h>

/* Simple streaming tag parser. Buffers partial pieces between calls (in the TiParser). */
void ti_init(TiParser *parser) {
    parser->pos       = 0;
    parser->buffer[0] = '\0';
}

void ti_reset(TiParser *parser) {
    ti_init(parser);
}

static const struct {
    const char *open;
    const char *close;
    TI_Tag tag;
} tags[] = {
    {"<exec>", "</exec>", TI_TAG_EXEC},
    {"<think>", "</think>", TI_TAG_THINK},
    {"<save_memory>", "</save_memory>", TI_TAG_SAVE_MEMORY},
    {"<search_memory>", "</search_memory>", TI_TAG_SEARCH_MEMORY},
    {"<result>", "</result>", TI_TAG_RESULT},
};

/* Appends piece to parser->buffer (truncated if full). */
static void append_piece(TiParser *parser, const char *piece) {
    size_t space     = sizeof(parser->buffer) - 1 - parser->pos;
    size_t piece_len = strlen(piece);
    size_t to_copy   = piece_len < space ? piece_len : space;
    if (to_copy == 0) return;
    memcpy(parser->buffer + parser->pos, piece, to_copy);
    parser->pos += to_copy;
    parser->buffer[parser->pos] = '\0';
}

/* Copies the text between `start` and `close` into out_buf (truncated), then drops everything up
 * to the end of the closing tag from the buffer. */
static void consume_tag(TiParser *parser, const char *start, char *close, const char *close_tag,
                        char *out_buf, size_t out_buf_size) {
    size_t inner_len = (size_t)(close - start);
    size_t copy_len  = 0;
    if (out_buf_size > 0) copy_len = inner_len < out_buf_size - 1 ? inner_len : out_buf_size - 1;
    if (out_buf && out_buf_size > 0) {
        if (copy_len > 0) memcpy(out_buf, start, copy_len);
        out_buf[copy_len] = '\0';
    }
    char *rest      = close + strlen(close_tag);
    size_t rest_len = strlen(rest);
    memmove(parser->buffer, rest, rest_len + 1);
    parser->pos = rest_len;
}

TI_Tag ti_process_piece(TiParser *parser, const char *piece, char *out_buf, size_t out_buf_size) {
    if (!piece || piece[0] == '\0') return TI_TAG_NONE;
    append_piece(parser, piece);

    /* Look for any complete tag */
    for (size_t i = 0; i < sizeof(tags) / sizeof(tags[0]); i++) {
        char *open = strstr(parser->buffer, tags[i].open);
        if (!open) continue;
        char *start = open + strlen(tags[i].open);
        char *close = strstr(start, tags[i].close);
        if (!close) continue; /* wait for closing tag */
        consume_tag(parser, start, close, tags[i].close, out_buf, out_buf_size);
        return tags[i].tag;
    }
    return TI_TAG_NONE;
}
