/*
 * src/transformer/gen_parts.c
 *
 * Typed content parts for chat templates that need them (see transformer/gen_parts.h).
 */

#include "transformer/gen_parts.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tokenizer/chat_template.h"

int gen_template_wants_parts(const char *tmpl) {
    if (!tmpl || (!strstr(tmpl, "'type'") && !strstr(tmpl, "\"type\"") && !strstr(tmpl, ".type")))
        return 0;
    const char *roles[]    = {"user"};
    const char *contents[] = {"probe"};
    char *out              = chat_template_apply(tmpl, roles, contents, 1, "", "", 1);
    int wants              = out && !strstr(out, "probe");
    free(out);
    return wants;
}

/* A growing string; `err` latches an allocation failure. */
typedef struct {
    char *buf;
    size_t len, cap;
    int err;
} Text;

static void text_add(Text *t, const char *s, size_t n) {
    if (t->err) return;
    if (t->len + n + 1 > t->cap) {
        size_t cap = t->cap ? t->cap * 2 : 256;
        while (cap < t->len + n + 1) cap *= 2;
        char *grown = (char *)realloc(t->buf, cap);
        if (!grown) {
            t->err = 1;
            return;
        }
        t->buf = grown;
        t->cap = cap;
    }
    memcpy(t->buf + t->len, s, n);
    t->len += n;
    t->buf[t->len] = '\0';
}

static void text_raw(Text *t, const char *s) {
    text_add(t, s, strlen(s));
}

/* "s" as a JSON string: quote, backslash and control characters escaped. */
static void text_json_string(Text *t, const char *s) {
    text_raw(t, "\"");
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        char esc[8];
        if (c == '"' || c == '\\') {
            esc[0] = '\\';
            esc[1] = (char)c;
            text_add(t, esc, 2);
        } else if (c < 0x20) {
            snprintf(esc, sizeof(esc), "\\u%04x", c);
            text_add(t, esc, 6);
        } else {
            text_add(t, s, 1);
        }
    }
    text_raw(t, "\"");
}

char *gen_parts_messages_json(const char *const *roles, const char *const *contents, int n,
                              int image_at, int with_image_part) {
    Text t;
    memset(&t, 0, sizeof(t));
    text_raw(&t, "[");
    for (int i = 0; i < n; i++) {
        if (i) text_raw(&t, ",");
        text_raw(&t, "{\"role\":");
        text_json_string(&t, roles[i]);
        text_raw(&t, ",\"content\":[");
        if (i == image_at && with_image_part) text_raw(&t, "{\"type\":\"image\"},");
        text_raw(&t, "{\"type\":\"text\",\"text\":");
        text_json_string(&t, contents[i]);
        text_raw(&t, "}]}");
    }
    text_raw(&t, "]");
    if (t.err) {
        free(t.buf);
        return NULL;
    }
    return t.buf;
}
