#include "core/timer.h"

#include "platform/tn_sys.h"

int64_t timer_now_us(void) {
    return (int64_t)(tn_monotonic_ns() / 1000LL);
}

double timer_tokens_per_sec(int64_t start_us, int64_t end_us, int token_count) {
    if (end_us <= start_us || token_count <= 0) return 0.0;
    double elapsed_sec = (double)(end_us - start_us) / 1000000.0;
    return (double)token_count / elapsed_sec;
}
