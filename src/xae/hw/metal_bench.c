#include "metal_abi.h"
#include "metal_cpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int close_to(float got, float want, float tol) {
  float d = got - want;
  if (d < 0) d = -d;
  return d <= tol;
}

static int check_math(void) {
  float a[4] = {1, 2, 3, 4};
  float b[4] = {5, 6, 7, 8};
  float out[4];
  if (xae_metal_gemm_f32(a, b, out, 2, 2, 2) != 0) return 1;
  if (!close_to(out[0], 19, 1e-5f) || !close_to(out[1], 22, 1e-5f) || !close_to(out[2], 43, 1e-5f) || !close_to(out[3], 50, 1e-5f)) return 1;
  printf("gemm_f32 %.6g %.6g %.6g %.6g\n", out[0], out[1], out[2], out[3]);

  uint16_t ah[4], bh[4], oh[4];
  for (int i = 0; i < 4; i++) {
    ah[i] = xae_cpu_f32_to_f16(a[i]);
    bh[i] = xae_cpu_f32_to_f16(b[i]);
  }
  if (xae_metal_gemm_f16(ah, bh, oh, 2, 2, 2) != 0) return 1;
  printf("gemm_f16 %.6g %.6g %.6g %.6g\n", xae_cpu_f16_to_f32(oh[0]), xae_cpu_f16_to_f32(oh[1]), xae_cpu_f16_to_f32(oh[2]), xae_cpu_f16_to_f32(oh[3]));

  float x[32];
  memset(x, 0, sizeof x);
  x[0] = 1;
  x[1] = 2;
  x[2] = 3;
  x[3] = 4;
  uint8_t q8[34];
  memset(q8, 0, sizeof q8);
  uint16_t scale = xae_cpu_f32_to_f16(1.0f);
  memcpy(q8, &scale, 2);
  int8_t *qs = (int8_t *)(q8 + 2);
  qs[0] = 1;
  qs[1] = 1;
  qs[2] = 1;
  qs[3] = 1;
  float y = 0;
  if (xae_metal_gemv_q8(q8, x, &y, 1, 32) != 0) return 1;
  if (!close_to(y, 10, 1e-4f)) return 1;
  printf("gemv_q8 %.6g\n", y);

  uint8_t q4[18];
  memset(q4, 0, sizeof q4);
  memcpy(q4, &scale, 2);
  /* nibble 9 means value 1 after the -8 bias. Other nibbles stay 8 (value 0). */
  q4[2] = (uint8_t)(9 | (8 << 4));
  q4[3] = (uint8_t)(9 | (8 << 4));
  q4[4] = (uint8_t)(9 | (8 << 4));
  q4[5] = (uint8_t)(9 | (8 << 4));
  for (int i = 6; i < 18; i++) q4[i] = (uint8_t)(8 | (8 << 4));
  y = 0;
  if (xae_metal_gemv_q4(q4, x, &y, 1, 32) != 0) return 1;
  if (!close_to(y, 10, 1e-4f)) return 1;
  printf("gemv_q4 %.6g\n", y);

  float vx[2] = {3, 4};
  float w[2] = {1, 1};
  float rms[2];
  if (xae_metal_rmsnorm(vx, w, rms, 2, 1e-5f) != 0) return 1;
  printf("rms %.6g %.6g\n", rms[0], rms[1]);
  float soft_in[2] = {1, 1};
  float soft[2];
  if (xae_metal_softmax(soft_in, soft, 2) != 0) return 1;
  printf("softmax %.6g %.6g\n", soft[0], soft[1]);
  float rope[2] = {1, 0};
  if (xae_metal_rope(rope, 1, 2, 0, 10000) != 0) return 1;
  printf("rope %.6g %.6g\n", rope[0], rope[1]);
  float silu_in[1] = {0};
  float silu[1];
  if (xae_metal_silu(silu_in, silu, 1) != 0) return 1;
  printf("silu %.6g\n", silu[0]);
  float gelu[1];
  if (xae_metal_gelu(silu_in, gelu, 1) != 0) return 1;
  printf("gelu %.6g\n", gelu[0]);
  float qv[2] = {1, 0};
  float kv[2] = {1, 0};
  float vv[2] = {3, 4};
  float att[2];
  if (xae_metal_attention(qv, kv, vv, att, 1, 1, 2) != 0) return 1;
  printf("attn %.6g %.6g\n", att[0], att[1]);
  float kc[4] = {0, 0, 0, 0};
  float vc[4] = {0, 0, 0, 0};
  float kstep[2] = {1, 0};
  float vstep[2] = {3, 4};
  float attended[2];
  if (xae_metal_kv_attend(kc, vc, qv, kstep, vstep, attended, 1, 2, 2, 0) != 0) return 1;
  printf("kv %.6g %.6g\n", attended[0], attended[1]);
  return 0;
}

static int check_map(void) {
  char path[] = "/tmp/xae-metal-weight-XXXXXX";
  int fd = mkstemp(path);
  if (fd < 0) return 1;
  unsigned char bytes[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  if (write(fd, bytes, sizeof bytes) != (ssize_t)sizeof bytes) {
    close(fd);
    return 1;
  }
  close(fd);
  void *ptr = NULL;
  size_t length = 0, span = 0;
  if (xae_metal_map_weights(path, 1, &ptr, &length, &span) != 0) return 1;
  long page = sysconf(_SC_PAGESIZE);
  int aligned = ((uintptr_t)ptr % (uintptr_t)page) == 0 && (span % (size_t)page) == 0;
  int same = length == sizeof bytes && memcmp(ptr, bytes, sizeof bytes) == 0;
  printf("map %d %zu %d\n", aligned ? 1 : 0, span, same ? 1 : 0);
  xae_metal_unmap_weights(ptr, span);
  unlink(path);
  return aligned && same ? 0 : 1;
}

static double seconds_since(struct timespec start) {
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return (double)(now.tv_sec - start.tv_sec) + (double)(now.tv_nsec - start.tv_nsec) / 1e9;
}

static int bench(const char *weights) {
  const int rows = 256;
  const int inner = 256;
  const int steps = 20;
  float *matrix = NULL;
  float *x = calloc((size_t)inner, sizeof(float));
  float *y = calloc((size_t)rows, sizeof(float));
  void *mapped = NULL;
  size_t length = 0, span = 0;
  const float *a = NULL;
  if (!x || !y) return 1;
  for (int i = 0; i < inner; i++) x[i] = 0.01f * (float)((i % 7) - 3);
  if (weights) {
    if (xae_metal_map_weights(weights, 0, &mapped, &length, &span) != 0) {
      fprintf(stderr, "map failed\n");
      return 1;
    }
    if (length < sizeof(uint32_t) * 2) return 1;
    const uint32_t *hdr = mapped;
    if (hdr[0] != (uint32_t)rows || hdr[1] != (uint32_t)inner) {
      fprintf(stderr, "bench weights must be %d x %d f32 after an 8-byte header\n", rows, inner);
      return 1;
    }
    a = (const float *)(hdr + 2);
    printf("bytes %zu\n", length);
    long page = sysconf(_SC_PAGESIZE);
    printf("aligned %d\n", ((uintptr_t)mapped % (uintptr_t)page) == 0 ? 1 : 0);
  } else {
    matrix = calloc((size_t)rows * (size_t)inner, sizeof(float));
    if (!matrix) return 1;
    for (int i = 0; i < rows * inner; i++) matrix[i] = 0.001f * (float)((i % 11) - 5);
    a = matrix;
    printf("bytes 0\n");
    printf("aligned 0\n");
  }
  struct timespec start;
  clock_gettime(CLOCK_MONOTONIC, &start);
  for (int s = 0; s < steps; s++) {
    if (xae_metal_gemv_f32(a, x, y, rows, inner) != 0) return 1;
    float norm_w[1];
    (void)norm_w;
  }
  double elapsed = seconds_since(start);
  printf("device %s\n", xae_metal_available() ? "metal" : "cpu");
  printf("steps %d\n", steps);
  printf("seconds %.6f\n", elapsed);
  printf("steps_per_s %.2f\n", elapsed > 0 ? (double)steps / elapsed : 0);
  free(matrix);
  free(x);
  free(y);
  if (mapped) xae_metal_unmap_weights(mapped, span);
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: xae-infer check | bench [weights.bin] | pad file\n");
    return 2;
  }
  if (strcmp(argv[1], "check") == 0) {
    if (check_math() != 0) return 1;
    if (check_map() != 0) return 1;
    printf("device %s\n", xae_metal_available() ? "metal" : "cpu");
    return 0;
  }
  if (strcmp(argv[1], "bench") == 0) return bench(argc > 2 ? argv[2] : NULL);
  if (strcmp(argv[1], "pad") == 0 && argc == 3) {
    void *ptr = NULL;
    size_t length = 0, span = 0;
    int rc = xae_metal_map_weights(argv[2], 1, &ptr, &length, &span);
    if (rc != 0) return 1;
    printf("padded %zu %zu\n", length, span);
    xae_metal_unmap_weights(ptr, span);
    return 0;
  }
  fprintf(stderr, "usage: xae-infer check | bench [weights.bin] | pad file\n");
  return 2;
}
