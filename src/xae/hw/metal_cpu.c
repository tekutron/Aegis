#include "metal_cpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>

uint16_t xae_cpu_f32_to_f16(float v) {
  uint32_t bits = 0;
  memcpy(&bits, &v, 4);
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = (int32_t)((bits >> 23) & 0xff) - 127 + 15;
  uint32_t frac = bits & 0x7fffffu;
  if (((bits >> 23) & 0xff) == 0xff) {
    uint16_t out = (uint16_t)(sign | 0x7c00u | (frac ? 0x200u : 0));
    return out;
  }
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    frac |= 0x800000u;
    uint32_t shift = (uint32_t)(1 - exp);
    uint32_t half = 1u << (shift + 12);
    uint32_t mant = frac >> (shift + 13);
    if ((frac & ((1u << (shift + 13)) - 1u)) > half || (mant & 1u)) mant++;
    return (uint16_t)(sign | mant);
  }
  if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
  uint32_t mant = frac >> 13;
  if ((frac & 0x1000u) && ((frac & 0x1fffu) || (mant & 1u))) {
    mant++;
    if (mant == 0x400u) {
      mant = 0;
      exp++;
      if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    }
  }
  return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

float xae_cpu_f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (h & 0x7c00u) >> 10;
  uint32_t frac = h & 0x03ffu;
  uint32_t bits;
  if (exp == 0) {
    if (frac == 0) bits = sign;
    else {
      exp = 127 - 14;
      while ((frac & 0x0400u) == 0) {
        frac <<= 1;
        exp--;
      }
      frac &= 0x03ffu;
      bits = sign | (exp << 23) | (frac << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (frac << 13);
  } else {
    bits = sign | ((exp + 112) << 23) | (frac << 13);
  }
  float out;
  memcpy(&out, &bits, 4);
  return out;
}

int xae_cpu_map(const char *path, int pad, void **ptr, size_t *length, size_t *span) {
  if (!path || !ptr || !length || !span) return -1;
  int fd = open(path, pad ? O_RDWR : O_RDONLY);
  if (fd < 0) return -1;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size < 0) {
    close(fd);
    return -1;
  }
  size_t len = (size_t)st.st_size;
  long page = sysconf(_SC_PAGESIZE);
  if (page < 1) page = 4096;
  size_t gpu = (len + (size_t)page - 1) & ~((size_t)page - 1);
  if (gpu == 0) gpu = (size_t)page;
  if (pad && gpu != len) {
    if (ftruncate(fd, (off_t)gpu) != 0) {
      close(fd);
      return -1;
    }
    len = gpu;
  }
  size_t map_len = pad ? gpu : len;
  if (map_len == 0) {
    close(fd);
    return -1;
  }
  void *p = mmap(NULL, map_len, PROT_READ | (pad ? PROT_WRITE : 0), MAP_SHARED, fd, 0);
  close(fd);
  if (p == MAP_FAILED) return -1;
  *ptr = p;
  *length = (size_t)st.st_size;
  *span = map_len;
  return 0;
}

int xae_cpu_unmap(void *ptr, size_t span) {
  if (!ptr || span == 0) return -1;
  return munmap(ptr, span);
}

int xae_cpu_gemm_f32(const float *a, const float *b, float *out, int rows, int inner, int cols) {
  if (!a || !b || !out || rows < 1 || inner < 1 || cols < 1) return -1;
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) {
      float sum = 0;
      for (int k = 0; k < inner; k++) sum += a[(size_t)i * (size_t)inner + (size_t)k] * b[(size_t)k * (size_t)cols + (size_t)j];
      out[(size_t)i * (size_t)cols + (size_t)j] = sum;
    }
  }
  return 0;
}

int xae_cpu_gemv_f32(const float *a, const float *x, float *out, int rows, int inner) {
  if (!a || !x || !out || rows < 1 || inner < 1) return -1;
  for (int i = 0; i < rows; i++) {
    float sum = 0;
    for (int k = 0; k < inner; k++) sum += a[(size_t)i * (size_t)inner + (size_t)k] * x[k];
    out[i] = sum;
  }
  return 0;
}

int xae_cpu_gemm_f16(const uint16_t *a, const uint16_t *b, uint16_t *out, int rows, int inner, int cols) {
  if (!a || !b || !out || rows < 1 || inner < 1 || cols < 1) return -1;
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) {
      float sum = 0;
      for (int k = 0; k < inner; k++) {
        sum += xae_cpu_f16_to_f32(a[(size_t)i * (size_t)inner + (size_t)k]) * xae_cpu_f16_to_f32(b[(size_t)k * (size_t)cols + (size_t)j]);
      }
      out[(size_t)i * (size_t)cols + (size_t)j] = xae_cpu_f32_to_f16(sum);
    }
  }
  return 0;
}

int xae_cpu_gemv_f16(const uint16_t *a, const uint16_t *x, uint16_t *out, int rows, int inner) {
  if (!a || !x || !out || rows < 1 || inner < 1) return -1;
  for (int i = 0; i < rows; i++) {
    float sum = 0;
    for (int k = 0; k < inner; k++) {
      sum += xae_cpu_f16_to_f32(a[(size_t)i * (size_t)inner + (size_t)k]) * xae_cpu_f16_to_f32(x[k]);
    }
    out[i] = xae_cpu_f32_to_f16(sum);
  }
  return 0;
}

typedef struct {
  uint16_t scale;
  int8_t qs[32];
} XaeQ8;

typedef struct {
  uint16_t scale;
  uint8_t qs[16];
} XaeQ4;

static int blocks_ok(int inner) { return inner > 0 && inner % 32 == 0; }

int xae_cpu_gemv_q8(const void *w, const float *x, float *out, int rows, int inner) {
  if (!w || !x || !out || !blocks_ok(inner) || rows < 1) return -1;
  const XaeQ8 *blocks = w;
  int nb = inner / 32;
  for (int r = 0; r < rows; r++) {
    float sum = 0;
    for (int b = 0; b < nb; b++) {
      const XaeQ8 *blk = &blocks[(size_t)r * (size_t)nb + (size_t)b];
      float scale = xae_cpu_f16_to_f32(blk->scale);
      for (int i = 0; i < 32; i++) sum += scale * (float)blk->qs[i] * x[b * 32 + i];
    }
    out[r] = sum;
  }
  return 0;
}

int xae_cpu_gemv_q4(const void *w, const float *x, float *out, int rows, int inner) {
  if (!w || !x || !out || !blocks_ok(inner) || rows < 1) return -1;
  const XaeQ4 *blocks = w;
  int nb = inner / 32;
  for (int r = 0; r < rows; r++) {
    float sum = 0;
    for (int b = 0; b < nb; b++) {
      const XaeQ4 *blk = &blocks[(size_t)r * (size_t)nb + (size_t)b];
      float scale = xae_cpu_f16_to_f32(blk->scale);
      for (int i = 0; i < 32; i++) {
        uint8_t byte = blk->qs[i < 16 ? i : i - 16];
        int nibble = i < 16 ? (byte & 0x0f) : (byte >> 4);
        sum += scale * (float)(nibble - 8) * x[b * 32 + i];
      }
    }
    out[r] = sum;
  }
  return 0;
}

int xae_cpu_rmsnorm(const float *x, const float *w, float *out, int n, float eps) {
  if (!x || !w || !out || n < 1 || !(eps >= 0)) return -1;
  float sum = 0;
  for (int i = 0; i < n; i++) sum += x[i] * x[i];
  float scale = 1.0f / sqrtf(sum / (float)n + eps);
  for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
  return 0;
}

int xae_cpu_softmax(const float *x, float *out, int n) {
  if (!x || !out || n < 1) return -1;
  float max = x[0];
  for (int i = 1; i < n; i++) if (x[i] > max) max = x[i];
  float sum = 0;
  for (int i = 0; i < n; i++) {
    out[i] = expf(x[i] - max);
    sum += out[i];
  }
  if (!(sum > 0)) return -1;
  for (int i = 0; i < n; i++) out[i] /= sum;
  return 0;
}

int xae_cpu_rope(float *x, int heads, int head_dim, int pos, float theta) {
  if (!x || heads < 1 || head_dim < 2 || (head_dim % 2) != 0 || !(theta > 0) || pos < 0) return -1;
  for (int h = 0; h < heads; h++) {
    float *row = x + (size_t)h * (size_t)head_dim;
    for (int i = 0; i < head_dim; i += 2) {
      float freq = 1.0f / powf(theta, (float)i / (float)head_dim);
      float ang = (float)pos * freq;
      float c = cosf(ang);
      float s = sinf(ang);
      float x0 = row[i];
      float x1 = row[i + 1];
      row[i] = x0 * c - x1 * s;
      row[i + 1] = x0 * s + x1 * c;
    }
  }
  return 0;
}

int xae_cpu_silu(const float *x, float *out, int n) {
  if (!x || !out || n < 0) return -1;
  for (int i = 0; i < n; i++) {
    float v = x[i];
    out[i] = v / (1.0f + expf(-v));
  }
  return 0;
}

int xae_cpu_gelu(const float *x, float *out, int n) {
  if (!x || !out || n < 0) return -1;
  for (int i = 0; i < n; i++) {
    float v = x[i];
    float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    out[i] = 0.5f * v * (1.0f + tanhf(inner));
  }
  return 0;
}

int xae_cpu_attention(const float *q, const float *k, const float *v, float *out, int rows, int keys, int d) {
  if (!q || !k || !v || !out || rows < 1 || keys < 1 || d < 1) return -1;
  float scale = 1.0f / sqrtf((float)d);
  float *scores = malloc((size_t)keys * sizeof(float));
  if (!scores) return -1;
  for (int i = 0; i < rows; i++) {
    float max = -INFINITY;
    for (int j = 0; j < keys; j++) {
      float score = 0;
      for (int t = 0; t < d; t++) score += q[(size_t)i * (size_t)d + (size_t)t] * k[(size_t)j * (size_t)d + (size_t)t];
      scores[j] = score * scale;
      if (scores[j] > max) max = scores[j];
    }
    float sum = 0;
    for (int j = 0; j < keys; j++) {
      scores[j] = expf(scores[j] - max);
      sum += scores[j];
    }
    if (!(sum > 0)) {
      free(scores);
      return -1;
    }
    for (int t = 0; t < d; t++) out[(size_t)i * (size_t)d + (size_t)t] = 0;
    for (int j = 0; j < keys; j++) {
      float p = scores[j] / sum;
      for (int t = 0; t < d; t++) out[(size_t)i * (size_t)d + (size_t)t] += p * v[(size_t)j * (size_t)d + (size_t)t];
    }
  }
  free(scores);
  return 0;
}

int xae_cpu_kv_attend(float *k_cache, float *v_cache, const float *q, const float *k, const float *v, float *out, int heads, int head_dim, int max_seq, int pos) {
  if (!k_cache || !v_cache || !q || !k || !v || !out) return -1;
  if (heads < 1 || head_dim < 1 || max_seq < 1 || pos < 0 || pos >= max_seq) return -1;
  size_t head = (size_t)head_dim;
  for (int h = 0; h < heads; h++) {
    memcpy(k_cache + ((size_t)pos * (size_t)heads + (size_t)h) * head, k + (size_t)h * head, head * sizeof(float));
    memcpy(v_cache + ((size_t)pos * (size_t)heads + (size_t)h) * head, v + (size_t)h * head, head * sizeof(float));
  }
  /* Attend each head against cache positions 0..pos. Layout is [seq, heads, dim]. */
  float *scores = malloc((size_t)(pos + 1) * sizeof(float));
  if (!scores) return -1;
  float scale = 1.0f / sqrtf((float)head_dim);
  for (int h = 0; h < heads; h++) {
    const float *qh = q + (size_t)h * head;
    float max = -INFINITY;
    for (int s = 0; s <= pos; s++) {
      const float *kh = k_cache + ((size_t)s * (size_t)heads + (size_t)h) * head;
      float score = 0;
      for (int t = 0; t < head_dim; t++) score += qh[t] * kh[t];
      scores[s] = score * scale;
      if (scores[s] > max) max = scores[s];
    }
    float sum = 0;
    for (int s = 0; s <= pos; s++) {
      scores[s] = expf(scores[s] - max);
      sum += scores[s];
    }
    if (!(sum > 0)) {
      free(scores);
      return -1;
    }
    float *oh = out + (size_t)h * head;
    for (int t = 0; t < head_dim; t++) oh[t] = 0;
    for (int s = 0; s <= pos; s++) {
      float p = scores[s] / sum;
      const float *vh = v_cache + ((size_t)s * (size_t)heads + (size_t)h) * head;
      for (int t = 0; t < head_dim; t++) oh[t] += p * vh[t];
    }
  }
  free(scores);
  return 0;
}
