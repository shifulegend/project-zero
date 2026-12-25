#ifndef TN_RUNTIME_GGUF_LOAD_MTP_H
#define TN_RUNTIME_GGUF_LOAD_MTP_H

#include "core/config.h"
#include "core/error.h"
#include "core/gguf_reader.h"
#include "core/moe_config.h"
#include "core/mtp.h"

/* Loads the MTP block (blk.<n_layers>.*, Q4_0 or any dequantisable type) as F16 matrices and F32
 * norms. TN_ERR_UNSUPPORTED when the file has no MTP block; TN_ERR_INVALID_WEIGHTS on a missing or
 * mis-shaped tensor. `*m` is zeroed first and freed by mtp_free(). */
TernaryError mtp_load(MtpHead *m, const GGUFHeader *hdr, const Config *cfg, const MoEConfig *mc,
                      int max_seq);

#endif /* TN_RUNTIME_GGUF_LOAD_MTP_H */
