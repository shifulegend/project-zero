/*
 * api/embeddings_response.c -- the reply of POST /v1/embeddings: OpenAI's {"object":"list",
 * "data":[{"object":"embedding","index","embedding"}],"model","usage"}. The vector is a JSON array
 * of floats, or (encoding_format "base64") the little-endian float32 bytes in base64, which is
 * what openai-python asks for by default.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "api/embeddings_request.h"
#include "json/json_write.h"

static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/* Appends `n` bytes as base64 (padded). */
static void jb_base64(JsonBuf *jb, const uint8_t *in, size_t n) {
    for (size_t i = 0; i < n; i += 3) {
        uint32_t v = (uint32_t)in[i] << 16 | (i + 1 < n ? (uint32_t)in[i + 1] << 8 : 0) |
                     (i + 2 < n ? in[i + 2] : 0);
        char q[5] = {B64[v >> 18 & 63], B64[v >> 12 & 63], i + 1 < n ? B64[v >> 6 & 63] : '=',
                     i + 2 < n ? B64[v & 63] : '=', '\0'};
        jb_raw(jb, q);
    }
}

/* The float32 bytes of one vector, little-endian whatever the host. */
static void jb_floats_base64(JsonBuf *jb, const float *v, int dim) {
    uint8_t *bytes = (uint8_t *)malloc((size_t)dim * 4);
    if (!bytes) {
        jb->err = 1;
        return;
    }
    for (int i = 0; i < dim; i++) {
        uint32_t bits;
        memcpy(&bits, &v[i], 4);
        for (int b = 0; b < 4; b++) bytes[i * 4 + b] = (uint8_t)(bits >> (8 * b));
    }
    jb_raw(jb, "\"");
    jb_base64(jb, bytes, (size_t)dim * 4);
    jb_raw(jb, "\"");
    free(bytes);
}

/* float32 has 24 bits of mantissa: 9 significant digits round-trip it exactly. */
static void jb_floats_array(JsonBuf *jb, const float *v, int dim) {
    jb_raw(jb, "[");
    for (int i = 0; i < dim; i++) {
        char t[32];
        snprintf(t, sizeof(t), "%s%.9g", i ? "," : "", (double)v[i]);
        jb_raw(jb, t);
    }
    jb_raw(jb, "]");
}

char *embeddings_format_response(const EmbeddingsRequest *req, const float *vecs, int dim,
                                 const char *model, int prompt_tokens) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"object\":\"list\",\"data\":[");
    for (int i = 0; i < req->n_inputs; i++) {
        jb_raw(&jb, i ? ",{\"object\":\"embedding\",\"index\":"
                      : "{\"object\":\"embedding\",\"index\":");
        jb_int(&jb, i);
        jb_raw(&jb, ",\"embedding\":");
        const float *v = vecs + (size_t)i * (size_t)dim;
        if (req->base64)
            jb_floats_base64(&jb, v, dim);
        else
            jb_floats_array(&jb, v, dim);
        jb_raw(&jb, "}");
    }
    jb_raw(&jb, "],\"model\":");
    jb_str(&jb, model);
    jb_raw(&jb, ",\"usage\":{\"prompt_tokens\":");
    jb_int(&jb, prompt_tokens);
    jb_raw(&jb, ",\"total_tokens\":");
    jb_int(&jb, prompt_tokens);
    jb_raw(&jb, "}}");
    return jb_finish(&jb);
}
