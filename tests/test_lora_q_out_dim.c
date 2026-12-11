/* LoRA header field q_out_dim (bytes 40..43): Qwen3.5 q_proj emits [query|gate] (2*q_dim) while
 * O reads q_dim. Every value is fp16 1.0 so the file needs no float->half encoder. */
#include <stdint.h>
#include <stdio.h>

#include "core/lora.h"
#include "test_harness.h"

static void put_ones(FILE *f, int count) {
    uint16_t one = 0x3C00;
    for (int i = 0; i < count; i++) fwrite(&one, 2, 1, f);
}

static void write_file(const char *path, int dim, int q_dim, int q_out, int kv, int hidden) {
    FILE *f        = fopen(path, "wb");
    uint32_t magic = LORA_BIN_MAGIC, version = 1;
    int32_t rank = 2, mask = (1 << LORA_TARGET_Q) | (1 << LORA_TARGET_O);
    int32_t hdr[6]   = {0, dim, hidden, mask, kv, q_dim};
    float alpha      = 2.0f;
    int32_t n_layers = 1, q_out_field = q_out;
    uint8_t zero[20] = {0};
    fwrite(&magic, 4, 1, f);
    fwrite(&version, 4, 1, f);
    fwrite(&n_layers, 4, 1, f);
    fwrite(&rank, 4, 1, f);
    fwrite(&alpha, 4, 1, f);
    fwrite(&hdr[1], 4, 5, f);
    fwrite(&q_out_field, 4, 1, f);
    fwrite(zero, 1, 20, f);
    put_ones(f, 2 * dim);   /* Q A: rank x dim */
    put_ones(f, q_out * 2); /* Q B: q_out x rank */
    put_ones(f, 2 * q_dim); /* O A: rank x q_dim */
    put_ones(f, dim * 2);   /* O B: dim x rank */
    fclose(f);
}

static void test_q_out_dim_loads(void) {
    const char *path = "/tmp/tn_test_lora_qout.bin";
    write_file(path, 8, 6, 12, 4, 16);
    LoRAWeights lora;
    TEST_ASSERT_EQ(lora_load_q(&lora, path, 8, 6, 12, 4, 16, 1), TN_OK, "q_out_dim file loads");
    TEST_ASSERT(lora.q != NULL && lora.o != NULL, "q and o modules present");
    lora_free(&lora);
    TEST_ASSERT(lora_load_q(&lora, path, 8, 6, 6, 4, 16, 1) != TN_OK, "wrong q_out_dim refused");
    lora_free(&lora);
    TEST_ASSERT(lora_load_ex(&lora, path, 8, 6, 4, 16, 1) != TN_OK, "legacy loader refuses it");
    lora_free(&lora);
    remove(path);
}

int main(void) {
    RUN_TEST(test_q_out_dim_loads);
    TEST_SUMMARY();
}
