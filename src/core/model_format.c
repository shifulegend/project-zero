#include "core/model_format.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "core/gguf_reader.h"
#include "core/platform.h"

TnModelFormat tn_model_format_detect(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return TN_MODEL_FORMAT_UNREADABLE;
    uint32_t magic = 0;
    size_t n       = fread(&magic, 1, sizeof magic, f);
    fclose(f);
    if (n < sizeof magic) return TN_MODEL_FORMAT_EMPTY;
    if (magic == GGUF_MAGIC) return TN_MODEL_FORMAT_GGUF;
    if (magic == TN_MAGIC) return TN_MODEL_FORMAT_NATIVE;
    return TN_MODEL_FORMAT_UNKNOWN;
}

const char *tn_model_format_problem(TnModelFormat fmt) {
    if (fmt == TN_MODEL_FORMAT_UNREADABLE) return "Failed to open model file";
    if (fmt == TN_MODEL_FORMAT_EMPTY) return "Invalid or empty model file";
    if (fmt == TN_MODEL_FORMAT_UNKNOWN) return "Invalid model file (not GGUF or native ternary)";
    return "";
}
