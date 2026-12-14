#include "metal_abi.h"
#include "metal_cpu.h"

/* Linux, and any host without a Metal device. Every entry is the CPU kernel. */

int xae_metal_available(void) { return 0; }

int xae_metal_map_weights(const char *path, int pad, void **ptr, size_t *length, size_t *span) {
  return xae_cpu_map(path, pad, ptr, length, span);
}

int xae_metal_unmap_weights(void *ptr, size_t span) { return xae_cpu_unmap(ptr, span); }

int xae_metal_gemm_f32(const float *a, const float *b, float *out, int rows, int inner, int cols) {
  return xae_cpu_gemm_f32(a, b, out, rows, inner, cols);
}
int xae_metal_gemv_f32(const float *a, const float *x, float *out, int rows, int inner) {
  return xae_cpu_gemv_f32(a, x, out, rows, inner);
}
int xae_metal_gemm_f16(const uint16_t *a, const uint16_t *b, uint16_t *out, int rows, int inner, int cols) {
  return xae_cpu_gemm_f16(a, b, out, rows, inner, cols);
}
int xae_metal_gemv_f16(const uint16_t *a, const uint16_t *x, uint16_t *out, int rows, int inner) {
  return xae_cpu_gemv_f16(a, x, out, rows, inner);
}
int xae_metal_gemv_q8(const void *w, const float *x, float *out, int rows, int inner) {
  return xae_cpu_gemv_q8(w, x, out, rows, inner);
}
int xae_metal_gemv_q4(const void *w, const float *x, float *out, int rows, int inner) {
  return xae_cpu_gemv_q4(w, x, out, rows, inner);
}
int xae_metal_rmsnorm(const float *x, const float *w, float *out, int n, float eps) {
  return xae_cpu_rmsnorm(x, w, out, n, eps);
}
int xae_metal_softmax(const float *x, float *out, int n) { return xae_cpu_softmax(x, out, n); }
int xae_metal_rope(float *x, int heads, int head_dim, int pos, float theta) {
  return xae_cpu_rope(x, heads, head_dim, pos, theta);
}
int xae_metal_silu(const float *x, float *out, int n) { return xae_cpu_silu(x, out, n); }
int xae_metal_gelu(const float *x, float *out, int n) { return xae_cpu_gelu(x, out, n); }
int xae_metal_attention(const float *q, const float *k, const float *v, float *out, int rows, int keys, int d) {
  return xae_cpu_attention(q, k, v, out, rows, keys, d);
}
int xae_metal_kv_attend(float *k_cache, float *v_cache, const float *q, const float *k, const float *v, float *out, int heads, int head_dim, int max_seq, int pos) {
  return xae_cpu_kv_attend(k_cache, v_cache, q, k, v, out, heads, head_dim, max_seq, pos);
}
