/*
 * Phase 22.3 — src/cli/md_render.c
 * See include/cli/md_render.h for responsibility.
 */

#include "cli/md_render.h"

#include <stdlib.h>
#include <string.h>

#include "cli/color.h"

#define MD_INITIAL_CAP 256

/* Safety valve: if an opening marker (code fence/bold/inline-code) hasn't
 * found its closing counterpart within this many buffered bytes, stop
 * waiting and emit everything as plain text instead. Without this, a
 * generation that opens a code fence and never closes it (e.g. max_tokens
 * cuts it off mid-block — common in practice) would buffer the ENTIRE rest
 * of the response and only show it at the final flush, defeating live
 * streaming. 4 KiB comfortably covers real code blocks while bounding the
 * worst case. */
#define MD_MAX_PENDING_UNCLOSED 4096

void md_render_init(MdRenderState *st, FILE *out, int color_enabled) {
    st->buf           = (char *)malloc(MD_INITIAL_CAP);
    st->len           = 0;
    st->cap           = st->buf ? MD_INITIAL_CAP : 0;
    st->out           = out;
    st->color_enabled = color_enabled;
}

void md_render_free(MdRenderState *st) {
    free(st->buf);
    st->buf = NULL;
    st->len = st->cap = 0;
}

static int md_ensure_cap(MdRenderState *st, size_t extra) {
    if (st->len + extra <= st->cap) return 1;
    size_t new_cap = st->cap == 0 ? MD_INITIAL_CAP : st->cap * 2;
    while (new_cap < st->len + extra) new_cap *= 2;
    char *nb = (char *)realloc(st->buf, new_cap);
    if (!nb) return 0;
    st->buf = nb;
    st->cap = new_cap;
    return 1;
}

/* Finds needle in buf[start..len), returns index or -1. */
static long md_find(const char *buf, size_t len, const char *needle, size_t nlen, size_t start) {
    if (nlen == 0 || len < nlen) return -1;
    for (size_t i = start; i + nlen <= len; i++) {
        if (memcmp(buf + i, needle, nlen) == 0) return (long)i;
    }
    return -1;
}

/* Finds the earliest standalone single backtick (i.e. not the start of a
 * "```" fence marker) at or after start. */
static long md_find_single_backtick(const char *buf, size_t len, size_t start) {
    for (size_t i = start; i < len; i++) {
        if (buf[i] != '`') continue;
        int is_fence = (i + 2 < len && buf[i + 1] == '`' && buf[i + 2] == '`');
        if (!is_fence) return (long)i;
        i += 2; /* skip the rest of the fence marker */
    }
    return -1;
}

static void md_emit_raw(MdRenderState *st, const char *s, size_t n) {
    if (n > 0) fwrite(s, 1, n, st->out);
}

static void md_emit_styled(MdRenderState *st, const char *s, size_t n, const char *ansi_code) {
    if (st->color_enabled) fputs(tn_color(1, ansi_code), st->out);
    md_emit_raw(st, s, n);
    if (st->color_enabled) fputs(TN_ANSI_RESET, st->out);
}

/* Removes the first n bytes from the pending buffer (already emitted). */
static void md_consume(MdRenderState *st, size_t n) {
    if (n >= st->len) {
        st->len = 0;
        return;
    }
    memmove(st->buf, st->buf + n, st->len - n);
    st->len -= n;
}

/* An opening marker found in the pending buffer. */
typedef struct {
    long pos; /* index of the marker, -1 when none */
    size_t len;
    const char *str;
} MdMarker;

/* Keep (pos, len, str) when it is the earliest candidate so far; ties keep the earlier call. */
static void md_consider(MdMarker *m, long pos, size_t len, const char *str) {
    if (pos < 0 || (m->pos >= 0 && pos >= m->pos)) return;
    m->pos = pos;
    m->len = len;
    m->str = str;
}

/* The earliest opening marker in the buffer: fence, then bold, then single backtick on ties. */
static MdMarker md_next_marker(const MdRenderState *st) {
    MdMarker m = {-1, 0, NULL};
    md_consider(&m, md_find(st->buf, st->len, "```", 3, 0), 3, "```");
    md_consider(&m, md_find(st->buf, st->len, "**", 2, 0), 2, "**");
    md_consider(&m, md_find_single_backtick(st->buf, st->len, 0), 1, "`");
    return m;
}

/* No opening marker anywhere in the buffer. Emit everything except a small safety tail, in case
 * the next piece continues a multi-char marker split across the boundary (worst case: "``"
 * pending, "`" arrives next to complete "```"). */
static void md_emit_unmarked(MdRenderState *st) {
    size_t hold_back = (st->len > 2) ? 2 : st->len;
    size_t emit_len  = st->len - hold_back;
    md_emit_raw(st, st->buf, emit_len);
    md_consume(st, emit_len);
}

/* An opening marker at pos has no closing one yet. Past MD_MAX_PENDING_UNCLOSED buffered bytes
 * give up and emit everything as plain text so streaming isn't stalled indefinitely; otherwise
 * emit what precedes the marker and keep the marker onward buffered. */
static void md_emit_unclosed(MdRenderState *st, size_t pos) {
    size_t upto = (st->len - pos > MD_MAX_PENDING_UNCLOSED) ? st->len : pos;
    md_emit_raw(st, st->buf, upto);
    md_consume(st, upto);
}

/* Complete construct: [m->pos, m->pos+m->len) .. [close, close+m->len). */
static void md_emit_construct(MdRenderState *st, const MdMarker *m, size_t close) {
    size_t pos           = (size_t)m->pos;
    size_t content_start = pos + m->len;
    const char *style    = (m->len == 3)   ? TN_ANSI_GREEN
                           : (m->len == 2) ? TN_ANSI_BOLD
                                           : TN_ANSI_CYAN;
    md_emit_raw(st, st->buf, pos);
    md_emit_styled(st, st->buf + content_start, close - content_start, style);
    md_consume(st, close + m->len);
}

/* Processes as much of the pending buffer as can be resolved right now,
 * leaving anything that might still be an incomplete construct buffered. */
static void md_process(MdRenderState *st) {
    for (;;) {
        MdMarker m = md_next_marker(st);
        if (m.pos < 0) {
            md_emit_unmarked(st);
            return;
        }
        long close = md_find(st->buf, st->len, m.str, m.len, (size_t)m.pos + m.len);
        if (close < 0) {
            md_emit_unclosed(st, (size_t)m.pos);
            return;
        }
        md_emit_construct(st, &m, (size_t)close);
        /* Loop again — more constructs may follow in the remaining buffer. */
    }
}

void md_render_feed(MdRenderState *st, const char *piece) {
    if (!piece) return;
    size_t plen = strlen(piece);
    if (plen == 0) return;
    if (!md_ensure_cap(st, plen)) {
        /* OOM: fail safe by flushing raw and dropping buffering for this piece. */
        md_emit_raw(st, st->buf, st->len);
        st->len = 0;
        md_emit_raw(st, piece, plen);
        return;
    }
    memcpy(st->buf + st->len, piece, plen);
    st->len += plen;
    md_process(st);
    fflush(st->out);
}

void md_render_flush(MdRenderState *st) {
    md_emit_raw(st, st->buf, st->len);
    st->len = 0;
    fflush(st->out);
}
