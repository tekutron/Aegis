#ifndef XAE_METAL_ABI_H
#define XAE_METAL_ABI_H

#include <stddef.h>
#include <stdint.h>

/* C ABI used by the Mac tool and by runKernel's host path.
   xae_metal_available is 0 when this process has no Metal device.
   On that path every call below runs the CPU kernels in metal_cpu.c.
   A mapped weight pointer is the mmap address. The GPU buffer, when a
   device exists, is newBufferWithBytesNoCopy of that pointer. */

int xae_metal_available(void);
int xae_metal_map_weights(const char *path, int pad, void **ptr, size_t *length, size_t *span);
int xae_metal_unmap_weights(void *ptr, size_t span);

int xae_metal_gemm_f32(const float *a, const float *b, float *out, int rows, int inner, int cols);
int xae_metal_gemv_f32(const float *a, const float *x, float *out, int rows, int inner);
int xae_metal_gemm_f16(const uint16_t *a, const uint16_t *b, uint16_t *out, int rows, int inner, int cols);
int xae_metal_gemv_f16(const uint16_t *a, const uint16_t *x, uint16_t *out, int rows, int inner);
int xae_metal_gemv_q8(const void *w, const float *x, float *out, int rows, int inner);
int xae_metal_gemv_q4(const void *w, const float *x, float *out, int rows, int inner);
int xae_metal_rmsnorm(const float *x, const float *w, float *out, int n, float eps);
int xae_metal_softmax(const float *x, float *out, int n);
int xae_metal_rope(float *x, int heads, int head_dim, int pos, float theta);
int xae_metal_silu(const float *x, float *out, int n);
int xae_metal_gelu(const float *x, float *out, int n);
int xae_metal_attention(const float *q, const float *k, const float *v, float *out, int rows, int keys, int d);
int xae_metal_kv_attend(float *k_cache, float *v_cache, const float *q, const float *k, const float *v, float *out, int heads, int head_dim, int max_seq, int pos);

#endif
