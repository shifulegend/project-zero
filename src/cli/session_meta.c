/* Metadata-only commands (issue #126): --plan-layers needs the model's layer count and
 * --watermark-detect its tokenizer, so they read the file header (and the tokenizer) and stop.
 * No hardware tuning, no thread pool, no weights, no KV cache: they run on a machine with less
 * RAM than the model, which is where --plan-layers is needed, and answer in milliseconds. */

#include <stdio.h>
#include <string.h>

#include "cli/session.h"
#include "core/log.h"
#include "memory/mapped_file.h"
#include "tokenizer/tokenizer.h"

/* The model's Config from the file header alone; 1 (reason printed) when it cannot be read. */
static int read_config(PzSession *ses) {
    if (mapped_file_open_lazy(&ses->mf, ses->args.input.model_path) != TN_OK) {
        TN_LOG_ERR("session_meta", "Failed to map model file: %s\n", ses->args.input.model_path);
        return 1;
    }
    TernaryError e = ses->is_gguf
                         ? (gguf_read_header(&ses->gguf_hdr, ses->mf.data, ses->mf.size) == TN_OK
                                ? config_from_gguf(&ses->p, &ses->gguf_hdr)
                                : TN_ERR_INVALID_CONFIG)
                         : config_read(&ses->p, ses->mf.data, ses->mf.size);
    if (e == TN_OK) return 0;
    TN_LOG_ERR("session_meta", "Invalid model configuration.\n");
    return 1;
}

/* Which command was asked for: 1 = --plan-layers, 2 = --watermark-detect, 0 = neither. A
 * --self-check or --perplexity run takes precedence over --watermark-detect, as it always did. */
static int metadata_command(const CliArgs *a) {
    if (a->dist.plan_layers) return 1;
    if (a->eval.self_check || a->eval.perplexity_file) return 0;
    return a->watermark.watermark_detect ? 2 : 0;
}

/* Frees what the header read and the tokenizer hold; nothing else was ever created. */
static void release_meta(PzSession *ses) {
    tokenizer_free(&ses->t);
    if (ses->is_gguf) gguf_header_free(&ses->gguf_hdr);
    mapped_file_close(&ses->mf);
}

int session_metadata_command(PzSession *ses) {
    int which = metadata_command(&ses->args);
    if (!which) return -1;
    if (session_probe_format(ses) != 0 || read_config(ses) != 0) {
        release_meta(ses);
        return 1;
    }
    if (which == 1) {
        session_plan_layers(ses);
    } else if (session_setup_tokenizer(ses) != 0) {
        ses->exit_code = 1;
    } else {
        session_watermark_detect(ses);
    }
    release_meta(ses);
    return ses->exit_code;
}
