/* Portable numeric core. Same loops the JS fallback runs.
   Native:  gcc -O2 -DAEGIS_DEMO -o numeric src/aegis/port/numeric.c -lm
   Wasm:    clang --target=wasm32-unknown-unknown -O2 -nostdlib -DAEGIS_WASM
   Every buffer is packed row-major. The caller owns the memory.
   aegis_attention and aegis_step do not allocate; a NULL scratch pointer fails. */
#include <stdint.h>

#if defined(AEGIS_WASM)
#include <stddef.h>
#else
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#endif

#if !defined(AEGIS_ARENA_BYTES)
#define AEGIS_ARENA_BYTES (8 * 1024 * 1024)
#endif

#if defined(AEGIS_WASM)
static unsigned char aegis_arena_mem[AEGIS_ARENA_BYTES];

unsigned aegis_arena_base(void) { return (unsigned)(uintptr_t)aegis_arena_mem; }
unsigned aegis_arena_bytes(void) { return (unsigned)AEGIS_ARENA_BYTES; }

/* Freestanding. The optimizer turns zero-fills into these. */
void *memset(void *dst, int c, size_t n) {
  unsigned char *d = (unsigned char *)dst;
  for (size_t i = 0; i < n; i++) d[i] = (unsigned char)c;
  return dst;
}

void *memcpy(void *dst, const void *src, size_t n) {
  unsigned char *d = (unsigned char *)dst;
  const unsigned char *s = (const unsigned char *)src;
  for (size_t i = 0; i < n; i++) d[i] = s[i];
  return dst;
}

static double aegis_inf(void) {
  union {
    uint64_t u;
    double d;
  } v;
  v.u = 0x7ff0000000000000ULL;
  return v.d;
}

static double aegis_nan(void) {
  union {
    uint64_t u;
    double d;
  } v;
  v.u = 0x7ff8000000000000ULL;
  return v.d;
}

static double aegis_ldexp(double x, int n) {
  union {
    uint64_t u;
    double d;
  } v;
  v.d = x;
  int exp = (int)((v.u >> 52) & 0x7ff);
  if (exp == 0) return x == 0 ? x : x * aegis_ldexp(1.0, n); /* subnormal: rare */
  if (exp == 0x7ff) return x;
  exp += n;
  if (exp >= 0x7ff) return x > 0 ? aegis_inf() : -aegis_inf();
  if (exp <= 0) return x > 0 ? 0.0 : -0.0;
  v.u = (v.u & 0x800fffffffffffffull) | ((uint64_t)exp << 52);
  return v.d;
}

/* exp(r) for |r| <= ln2/2, Taylor degree 14. */
static double aegis_exp_reduced(double r) {
  const double c1 = 1.0 / 87178291200.0; /* 14! */
  const double c2 = 1.0 / 6227020800.0;
  const double c3 = 1.0 / 479001600.0;
  const double c4 = 1.0 / 39916800.0;
  const double c5 = 1.0 / 3628800.0;
  const double c6 = 1.0 / 362880.0;
  const double c7 = 1.0 / 40320.0;
  const double c8 = 1.0 / 5040.0;
  const double c9 = 1.0 / 720.0;
  const double c10 = 1.0 / 120.0;
  const double c11 = 1.0 / 24.0;
  const double c12 = 1.0 / 6.0;
  double p = c1;
  p = p * r + c2;
  p = p * r + c3;
  p = p * r + c4;
  p = p * r + c5;
  p = p * r + c6;
  p = p * r + c7;
  p = p * r + c8;
  p = p * r + c9;
  p = p * r + c10;
  p = p * r + c11;
  p = p * r + c12;
  p = p * r + 0.5;
  p = p * r + 1.0;
  return p * r + 1.0;
}

static double aegis_exp(double x) {
  if (x != x) return x;
  if (x > 709.78271289338397) return aegis_inf();
  if (x < -745.1332191019412) return 0.0;
  const double inv_ln2 = 1.4426950408889634;
  const double ln2_hi = 0.6931471803691238;
  const double ln2_lo = 1.9082149292705877e-10;
  double n_d = x * inv_ln2;
  double n = n_d >= 0 ? (double)(long long)(n_d + 0.5) : (double)(long long)(n_d - 0.5);
  double r = (x - n * ln2_hi) - n * ln2_lo;
  return aegis_ldexp(aegis_exp_reduced(r), (int)n);
}

static double aegis_log(double x) {
  if (x != x) return x;
  if (x < 0) return aegis_nan();
  if (x == 0) return -aegis_inf();
  union {
    uint64_t u;
    double d;
  } v;
  v.d = x;
  int exp = (int)((v.u >> 52) & 0x7ff) - 1023;
  v.u = (v.u & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL;
  double m = v.d;
  /* log(m), m in [1, 2), via artanh. */
  double z = (m - 1.0) / (m + 1.0);
  double z2 = z * z;
  double s = 1.0 / 31.0;
  for (int i = 14; i >= 0; i--) s = s * z2 + 1.0 / (double)(2 * i + 1);
  const double ln2 = 0.6931471805599453;
  return (2.0 * z) * s + (double)exp * ln2;
}

static double aegis_sqrt(double x) {
  if (x == 0) return x;
  if (x < 0 || x != x) return aegis_nan();
  if (x > 1e300) return aegis_inf();
  union {
    uint64_t u;
    double d;
  } v;
  v.d = x;
  v.u = (v.u >> 1) + 0x1ff8000000000000ULL;
  double y = v.d;
  y = 0.5 * (y + x / y);
  y = 0.5 * (y + x / y);
  y = 0.5 * (y + x / y);
  y = 0.5 * (y + x / y);
  y = 0.5 * (y + x / y);
  return y;
}

static double aegis_tanh(double x) {
  if (x > 20) return 1;
  if (x < -20) return -1;
  double e = aegis_exp(2.0 * x);
  return (e - 1.0) / (e + 1.0);
}
#else
static double aegis_inf(void) { return INFINITY; }
#define aegis_exp exp
#define aegis_log log
#define aegis_sqrt sqrt
#define aegis_tanh tanh
#endif

static int dims_ok(int n, int cap) { return n >= 0 && n <= cap; }

double aegis_dot(const double *a, const double *b, int n) {
  if (!a || !b || n < 0) return 0.0 / 0.0;
  double sum = 0;
  for (int i = 0; i < n; i++) sum += a[i] * b[i];
  return sum;
}

int aegis_gemm(const double *a, const double *b, double *out, int rows, int inner, int cols) {
  if (!a || !b || !out) return -1;
  if (!dims_ok(rows, 100000) || !dims_ok(inner, 100000) || !dims_ok(cols, 100000)) return -1;
  for (int i = 0; i < rows; i++) {
    const double *ai = a + (size_t)i * (size_t)inner;
    double *oi = out + (size_t)i * (size_t)cols;
    for (int j = 0; j < cols; j++) {
      double sum = 0;
      for (int k = 0; k < inner; k++) sum += ai[k] * b[(size_t)k * (size_t)cols + (size_t)j];
      oi[j] = sum;
    }
  }
  return 0;
}

int aegis_gemm_f32(const float *a, const float *b, float *out, int rows, int inner, int cols) {
  if (!a || !b || !out) return -1;
  if (!dims_ok(rows, 8192) || !dims_ok(inner, 8192) || !dims_ok(cols, 8192)) return -1;
  for (int i = 0; i < rows; i++) {
    const float *ai = a + (size_t)i * (size_t)inner;
    float *oi = out + (size_t)i * (size_t)cols;
    for (int j = 0; j < cols; j++) {
      float sum = 0;
      for (int k = 0; k < inner; k++) sum += ai[k] * b[(size_t)k * (size_t)cols + (size_t)j];
      oi[j] = sum;
    }
  }
  return 0;
}

int aegis_rmsnorm(const double *x, const double *w, double *out, int n, double eps) {
  if (!x || !w || !out || n <= 0 || !(eps >= 0)) return -1;
  double sum = 0;
  for (int i = 0; i < n; i++) sum += x[i] * x[i];
  double scale = 1.0 / aegis_sqrt(sum / (double)n + eps);
  for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
  return 0;
}

int aegis_silu(const double *x, double *out, int n) {
  if (!x || !out || n < 0) return -1;
  for (int i = 0; i < n; i++) {
    double v = x[i];
    out[i] = v / (1.0 + aegis_exp(-v));
  }
  return 0;
}

int aegis_gelu(const double *x, double *out, int n) {
  if (!x || !out || n < 0) return -1;
  for (int i = 0; i < n; i++) {
    double v = x[i];
    double inner = 0.7978845608028654 * (v + 0.044715 * v * v * v);
    out[i] = 0.5 * v * (1.0 + aegis_tanh(inner));
  }
  return 0;
}

int aegis_softmax(const double *x, double *out, int n) {
  if (!x || !out || n <= 0) return -1;
  double max = x[0];
  for (int i = 1; i < n; i++)
    if (x[i] > max) max = x[i];
  double sum = 0;
  for (int i = 0; i < n; i++) {
    out[i] = aegis_exp(x[i] - max);
    sum += out[i];
  }
  if (!(sum > 0)) return -1;
  for (int i = 0; i < n; i++) out[i] /= sum;
  return 0;
}

/* scores length is keys. NULL is an error — the previous malloc is gone. */
int aegis_attention(const double *q, const double *k, const double *v, double *out, int rows, int keys,
                    int d, double *scores) {
  if (!q || !k || !v || !out || !scores) return -1;
  if (rows < 0 || keys <= 0 || d <= 0) return -1;
  if (rows > 100000 || keys > 100000 || d > 100000) return -1;
  double scale = 1.0 / aegis_sqrt((double)d);
  for (int i = 0; i < rows; i++) {
    double max = -aegis_inf();
    const double *qi = q + (size_t)i * (size_t)d;
    for (int j = 0; j < keys; j++) {
      const double *kj = k + (size_t)j * (size_t)d;
      double score = 0;
      for (int t = 0; t < d; t++) score += qi[t] * kj[t];
      scores[j] = score * scale;
      if (scores[j] > max) max = scores[j];
    }
    double sum = 0;
    for (int j = 0; j < keys; j++) {
      scores[j] = aegis_exp(scores[j] - max);
      sum += scores[j];
    }
    if (!(sum > 0)) return -1;
    double *oi = out + (size_t)i * (size_t)d;
    for (int t = 0; t < d; t++) oi[t] = 0;
    for (int j = 0; j < keys; j++) {
      double p = scores[j] / sum;
      const double *vj = v + (size_t)j * (size_t)d;
      for (int t = 0; t < d; t++) oi[t] += p * vj[t];
    }
  }
  return 0;
}

/* scratch: gEmbed[V*D] gOut[D*V] logits[V] prob[V] dh[D] */
int aegis_step(double *embed, double *wout, const int *ids, int nIds, int V, int D, double lr, double *scratch,
               double *loss) {
  if (!embed || !wout || !ids || !scratch || !loss) return -1;
  if (nIds < 2 || V < 2 || D < 1 || !(lr > 0)) return -1;
  if (nIds > 10000000 || V > 100000 || D > 100000) return -1;
  double *gEmbed = scratch;
  double *gOut = gEmbed + (size_t)V * (size_t)D;
  double *logits = gOut + (size_t)D * (size_t)V;
  double *prob = logits + V;
  double *dh = prob + V;
  size_t embedN = (size_t)V * (size_t)D;
  for (size_t i = 0; i < embedN; i++) {
    gEmbed[i] = 0;
    gOut[i] = 0;
  }
  double total = 0;
  int pairs = nIds - 1;
  for (int t = 0; t < pairs; t++) {
    int id = ids[t];
    int target = ids[t + 1];
    if (id < 0 || target < 0 || id >= V || target >= V) return -1;
    const double *h = embed + (size_t)id * (size_t)D;
    double max = -aegis_inf();
    for (int v = 0; v < V; v++) {
      double s = 0;
      for (int d = 0; d < D; d++) s += h[d] * wout[(size_t)d * (size_t)V + (size_t)v];
      logits[v] = s;
      if (s > max) max = s;
    }
    double sum = 0;
    for (int v = 0; v < V; v++) {
      double e = aegis_exp(logits[v] - max);
      prob[v] = e;
      sum += e;
    }
    if (!(sum > 0)) return -1;
    for (int v = 0; v < V; v++) prob[v] /= sum;
    double p = prob[target] > 1e-12 ? prob[target] : 1e-12;
    total += -aegis_log(p);
    for (int d = 0; d < D; d++) dh[d] = 0;
    for (int v = 0; v < V; v++) {
      double grad = prob[v] - (v == target ? 1.0 : 0.0);
      for (int d = 0; d < D; d++) {
        gOut[(size_t)d * (size_t)V + (size_t)v] += h[d] * grad;
        dh[d] += wout[(size_t)d * (size_t)V + (size_t)v] * grad;
      }
    }
    for (int d = 0; d < D; d++) gEmbed[(size_t)id * (size_t)D + (size_t)d] += dh[d];
  }
  double scale = lr / (double)pairs;
  for (size_t i = 0; i < embedN; i++) {
    embed[i] -= scale * gEmbed[i];
    wout[i] -= scale * gOut[i];
  }
  *loss = total / (double)pairs;
  return 0;
}

#if defined(AEGIS_BENCH)
static double aegis_now_ms(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static double *bench_alloc(size_t n) {
  double *p = (double *)malloc(n * sizeof(double));
  if (!p) {
    fprintf(stderr, "bench alloc failed\n");
    exit(1);
  }
  for (size_t i = 0; i < n; i++) p[i] = (double)(i % 17) * 0.01;
  return p;
}

static void bench_gemm(int n, int reps) {
  double *a = bench_alloc((size_t)n * (size_t)n);
  double *b = bench_alloc((size_t)n * (size_t)n);
  double *c = bench_alloc((size_t)n * (size_t)n);
  if (aegis_gemm(a, b, c, n, n, n) != 0) exit(1);
  double t0 = aegis_now_ms();
  for (int i = 0; i < reps; i++) aegis_gemm(a, b, c, n, n, n);
  double ms = (aegis_now_ms() - t0) / (double)reps;
  printf("gemm %d %.6f %.6f\n", n, ms, c[0]);
  free(a);
  free(b);
  free(c);
}

static void bench_attn(int n, int reps) {
  double *q = bench_alloc((size_t)n * (size_t)n);
  double *k = bench_alloc((size_t)n * (size_t)n);
  double *v = bench_alloc((size_t)n * (size_t)n);
  double *o = bench_alloc((size_t)n * (size_t)n);
  double *s = bench_alloc((size_t)n);
  if (aegis_attention(q, k, v, o, n, n, n, s) != 0) exit(1);
  double t0 = aegis_now_ms();
  for (int i = 0; i < reps; i++) aegis_attention(q, k, v, o, n, n, n, s);
  double ms = (aegis_now_ms() - t0) / (double)reps;
  printf("attn %d %.6f %.6f\n", n, ms, o[0]);
  free(q);
  free(k);
  free(v);
  free(o);
  free(s);
}

int main(void) {
  bench_gemm(32, 40);
  bench_gemm(64, 12);
  bench_gemm(128, 4);
  bench_attn(32, 20);
  bench_attn(64, 6);
  return 0;
}
#elif defined(AEGIS_DEMO)
static int fail(const char *message) {
  fprintf(stderr, "%s\n", message);
  return 1;
}

int main(void) {
  if (aegis_attention(0, 0, 0, 0, 1, 1, 1, 0) != -1) return fail("null scores must fail");
  double a[3] = {1, 2, 3};
  double b[3] = {4, 5, 6};
  double left[4] = {1, 2, 3, 4};
  double right[4] = {5, 6, 7, 8};
  double gemm[4];
  double silu_in[1] = {1};
  double silu_out[1];
  double rms_x[2] = {3, 4};
  double rms_w[2] = {1, 1};
  double rms_out[2];
  double gelu_in[1] = {1};
  double gelu_out[1];
  double soft_in[2] = {0, 0};
  double soft_out[2];
  double q[4] = {1, 0, 0, 1};
  double k[4] = {1, 0, 0, 1};
  double v[4] = {2, 0, 0, 3};
  double y[4];
  double scores[2];
  if (aegis_gemm(left, right, gemm, 2, 2, 2) != 0) return fail("gemm");
  if (aegis_silu(silu_in, silu_out, 1) != 0) return fail("silu");
  if (aegis_rmsnorm(rms_x, rms_w, rms_out, 2, 1e-6) != 0) return fail("rmsnorm");
  if (aegis_gelu(gelu_in, gelu_out, 1) != 0) return fail("gelu");
  if (aegis_softmax(soft_in, soft_out, 2) != 0) return fail("softmax");
  if (aegis_attention(q, k, v, y, 2, 2, 2, scores) != 0) return fail("attention");
  enum { V = 4, D = 2 };
  double embed[V * D];
  double wout[D * V];
  for (int i = 0; i < V * D; i++) embed[i] = ((i * 17) % 100 - 50) / 500.0;
  for (int i = 0; i < D * V; i++) wout[i] = ((i * 13) % 100 - 50) / 500.0;
  int ids[4] = {0, 1, 2, 1};
  double scratch[2 * V * D + 2 * V + D];
  double loss = 0;
  if (aegis_step(embed, wout, ids, 4, V, D, 0.2, scratch, &loss) != 0) return fail("step");
  printf("%.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", aegis_dot(a, b, 3),
         gemm[0], gemm[1], gemm[2], gemm[3], silu_out[0], rms_out[0], gelu_out[0], soft_out[0], y[0], y[1],
         loss, embed[0]);
  return 0;
}
#endif
