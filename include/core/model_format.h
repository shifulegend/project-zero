#ifndef TN_CORE_MODEL_FORMAT_H
#define TN_CORE_MODEL_FORMAT_H

/* The kind of model file a path names, decided from its first four bytes. */
typedef enum {
    TN_MODEL_FORMAT_UNREADABLE = 0, /* cannot be opened */
    TN_MODEL_FORMAT_EMPTY,          /* fewer than four bytes: nothing to identify */
    TN_MODEL_FORMAT_UNKNOWN,        /* readable, but neither magic matches */
    TN_MODEL_FORMAT_GGUF,           /* "GGUF" */
    TN_MODEL_FORMAT_NATIVE          /* native ternary .bin (TN_MAGIC) */
} TnModelFormat;

TnModelFormat tn_model_format_detect(const char *path);

/* A one-line reason for a format that cannot be loaded (UNREADABLE, EMPTY, UNKNOWN). */
const char *tn_model_format_problem(TnModelFormat fmt);

#endif /* TN_CORE_MODEL_FORMAT_H */
