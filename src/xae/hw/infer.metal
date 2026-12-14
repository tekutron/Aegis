#include <metal_stdlib>
using namespace metal;

/* Inference kernels. One thread computes one output element, except kv_attend
   which uses one thread per head. Quantized blocks are 32 values, matching
   the CPU kernels in metal_cpu.c. f16 values are stored as half. */

constant int QGROUP = 32;

kernel void gemm_f32(device const float *A [[buffer(0)]],
                     device const float *B [[buffer(1)]],
                     device float *C [[buffer(2)]],
                     constant int *dims [[buffer(3)]],
                     uint2 tid [[thread_position_in_grid]]) {
  int rows = dims[0];
  int inner = dims[1];
  int cols = dims[2];
  int i = int(tid.y);
  int j = int(tid.x);
  if (i >= rows || j >= cols) return;
  float sum = 0;
  for (int k = 0; k < inner; k++) sum += A[i * inner + k] * B[k * cols + j];
  C[i * cols + j] = sum;
}

kernel void gemv_f32(device const float *A [[buffer(0)]],
                     device const float *x [[buffer(1)]],
                     device float *y [[buffer(2)]],
                     constant int *dims [[buffer(3)]],
                     uint tid [[thread_position_in_grid]]) {
  int rows = dims[0];
  int inner = dims[1];
  int i = int(tid);
  if (i >= rows) return;
  float sum = 0;
  for (int k = 0; k < inner; k++) sum += A[i * inner + k] * x[k];
  y[i] = sum;
}

kernel void gemm_f16(device const half *A [[buffer(0)]],
                     device const half *B [[buffer(1)]],
                     device half *C [[buffer(2)]],
                     constant int *dims [[buffer(3)]],
                     uint2 tid [[thread_position_in_grid]]) {
  int rows = dims[0];
  int inner = dims[1];
  int cols = dims[2];
  int i = int(tid.y);
  int j = int(tid.x);
  if (i >= rows || j >= cols) return;
  float sum = 0;
  for (int k = 0; k < inner; k++) sum += float(A[i * inner + k]) * float(B[k * cols + j]);
  C[i * cols + j] = half(sum);
}

kernel void gemv_f16(device const half *A [[buffer(0)]],
                     device const half *x [[buffer(1)]],
                     device half *y [[buffer(2)]],
                     constant int *dims [[buffer(3)]],
                     uint tid [[thread_position_in_grid]]) {
  int rows = dims[0];
  int inner = dims[1];
  int i = int(tid);
  if (i >= rows) return;
  float sum = 0;
  for (int k = 0; k < inner; k++) sum += float(A[i * inner + k]) * float(x[k]);
  y[i] = half(sum);
}

struct __attribute__((packed)) Q8Block { half scale; signed char qs[32]; };
struct __attribute__((packed)) Q4Block { half scale; uchar qs[16]; };

kernel void gemv_q8(device const Q8Block *W [[buffer(0)]],
                    device const float *x [[buffer(1)]],
                    device float *y [[buffer(2)]],
                    constant int *dims [[buffer(3)]],
                    uint tid [[thread_position_in_grid]]) {
  int rows = dims[0];
  int inner = dims[1];
  int i = int(tid);
  if (i >= rows || inner % QGROUP != 0) return;
  int nb = inner / QGROUP;
  float sum = 0;
  for (int b = 0; b < nb; b++) {
    Q8Block blk = W[i * nb + b];
    float scale = float(blk.scale);
    for (int t = 0; t < QGROUP; t++) sum += scale * float(blk.qs[t]) * x[b * QGROUP + t];
  }
  y[i] = sum;
}

kernel void gemv_q4(device const Q4Block *W [[buffer(0)]],
                    device const float *x [[buffer(1)]],
                    device float *y [[buffer(2)]],
                    constant int *dims [[buffer(3)]],
                    uint tid [[thread_position_in_grid]]) {
  int rows = dims[0];
  int inner = dims[1];
  int i = int(tid);
  if (i >= rows || inner % QGROUP != 0) return;
  int nb = inner / QGROUP;
  float sum = 0;
  for (int b = 0; b < nb; b++) {
    Q4Block blk = W[i * nb + b];
    float scale = float(blk.scale);
    for (int t = 0; t < QGROUP; t++) {
      uchar byte = blk.qs[t < 16 ? t : t - 16];
      int nibble = t < 16 ? int(byte & 0x0f) : int(byte >> 4);
      sum += scale * float(nibble - 8) * x[b * QGROUP + t];
    }
  }
  y[i] = sum;
}

kernel void rmsnorm(device const float *x [[buffer(0)]],
                    device const float *w [[buffer(1)]],
                    device float *y [[buffer(2)]],
                    constant float *pack [[buffer(3)]],
                    uint tid [[thread_position_in_grid]]) {
  int n = int(pack[0]);
  float eps = pack[1];
  if (int(tid) != 0 || n < 1) return;
  float sum = 0;
  for (int i = 0; i < n; i++) sum += x[i] * x[i];
  float scale = 1.0 / sqrt(sum / float(n) + eps);
  for (int i = 0; i < n; i++) y[i] = x[i] * scale * w[i];
}

kernel void softmax(device const float *x [[buffer(0)]],
                    device float *y [[buffer(1)]],
                    constant int *npack [[buffer(2)]],
                    uint tid [[thread_position_in_grid]]) {
  int n = npack[0];
  if (int(tid) != 0 || n < 1) return;
  float maxv = x[0];
  for (int i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];
  float sum = 0;
  for (int i = 0; i < n; i++) {
    y[i] = exp(x[i] - maxv);
    sum += y[i];
  }
  for (int i = 0; i < n; i++) y[i] = y[i] / sum;
}

kernel void rope(device float *x [[buffer(0)]],
                 constant int *pack [[buffer(1)]],
                 uint tid [[thread_position_in_grid]]) {
  int heads = pack[0];
  int head_dim = pack[1];
  int pos = pack[2];
  float theta = as_type<float>(pack[3]);
  int h = int(tid);
  if (h >= heads || head_dim < 2) return;
  device float *row = x + h * head_dim;
  for (int i = 0; i < head_dim; i += 2) {
    float freq = 1.0 / pow(theta, float(i) / float(head_dim));
    float ang = float(pos) * freq;
    float c = cos(ang);
    float s = sin(ang);
    float x0 = row[i];
    float x1 = row[i + 1];
    row[i] = x0 * c - x1 * s;
    row[i + 1] = x0 * s + x1 * c;
  }
}

kernel void silu(device const float *x [[buffer(0)]],
                 device float *y [[buffer(1)]],
                 constant int *npack [[buffer(2)]],
                 uint tid [[thread_position_in_grid]]) {
  int n = npack[0];
  int i = int(tid);
  if (i >= n) return;
  float v = x[i];
  y[i] = v / (1.0 + exp(-v));
}

kernel void gelu(device const float *x [[buffer(0)]],
                 device float *y [[buffer(1)]],
                 constant int *npack [[buffer(2)]],
                 uint tid [[thread_position_in_grid]]) {
  int n = npack[0];
  int i = int(tid);
  if (i >= n) return;
  float v = x[i];
  float inner = 0.7978845608028654 * (v + 0.044715 * v * v * v);
  y[i] = 0.5 * v * (1.0 + tanh(inner));
}

kernel void kv_attend(device const float *q [[buffer(0)]],
                      device const float *k_cache [[buffer(1)]],
                      device const float *v_cache [[buffer(2)]],
                      device float *y [[buffer(3)]],
                      constant int *pack [[buffer(4)]],
                      uint tid [[thread_position_in_grid]]) {
  int heads = pack[0];
  int head_dim = pack[1];
  int pos = pack[2];
  int h = int(tid);
  if (h >= heads || pos < 0) return;
  float scale = 1.0 / sqrt(float(head_dim));
  device const float *qh = q + h * head_dim;
  float maxv = -INFINITY;
  for (int s = 0; s <= pos; s++) {
    device const float *kh = k_cache + (s * heads + h) * head_dim;
    float score = 0;
    for (int t = 0; t < head_dim; t++) score += qh[t] * kh[t];
    score = score * scale;
    if (s == 0 || score > maxv) maxv = score;
  }
  float sum = 0;
  for (int s = 0; s <= pos; s++) {
    device const float *kh = k_cache + (s * heads + h) * head_dim;
    float score = 0;
    for (int t = 0; t < head_dim; t++) score += qh[t] * kh[t];
    sum += exp(score * scale - maxv);
  }
  for (int t = 0; t < head_dim; t++) y[h * head_dim + t] = 0;
  for (int s = 0; s <= pos; s++) {
    device const float *kh = k_cache + (s * heads + h) * head_dim;
    device const float *vh = v_cache + (s * heads + h) * head_dim;
    float score = 0;
    for (int t = 0; t < head_dim; t++) score += qh[t] * kh[t];
    float p = exp(score * scale - maxv) / sum;
    for (int t = 0; t < head_dim; t++) y[h * head_dim + t] += p * vh[t];
  }
}
