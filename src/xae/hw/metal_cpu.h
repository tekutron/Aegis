#ifndef XAE_METAL_CPU_H
#define XAE_METAL_CPU_H

#include <stddef.h>
#include <stdint.h>

/* CPU math for the inference kernels. The Metal shim calls these when no
   device is present, and the formulas match src/xae/numeric.ts. */

int xae_cpu_map(const char *path, int pad, void **ptr, size_t *length, size_t *span);
int xae_cpu_unmap(void *ptr, size_t span);

int xae_cpu_gemm_f32(const float *a, const float *b, float *out, int rows, int inner, int cols);
int xae_cpu_gemv_f32(const float *a, const float *x, float *out, int rows, int inner);
int xae_cpu_gemm_f16(const uint16_t *a, const uint16_t *b, uint16_t *out, int rows, int inner, int cols);
int xae_cpu_gemv_f16(const uint16_t *a, const uint16_t *x, uint16_t *out, int rows, int inner);
int xae_cpu_gemv_q8(const void *w, const float *x, float *out, int rows, int inner);
int xae_cpu_gemv_q4(const void *w, const float *x, float *out, int rows, int inner);
int xae_cpu_rmsnorm(const float *x, const float *w, float *out, int n, float eps);
int xae_cpu_softmax(const float *x, float *out, int n);
int xae_cpu_rope(float *x, int heads, int head_dim, int pos, float theta);
int xae_cpu_silu(const float *x, float *out, int n);
int xae_cpu_gelu(const float *x, float *out, int n);
int xae_cpu_attention(const float *q, const float *k, const float *v, float *out, int rows, int keys, int d);
int xae_cpu_kv_attend(float *k_cache, float *v_cache, const float *q, const float *k, const float *v, float *out, int heads, int head_dim, int max_seq, int pos);

uint16_t xae_cpu_f32_to_f16(float v);
float xae_cpu_f16_to_f32(uint16_t h);

#endif
