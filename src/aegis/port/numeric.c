/* Portable numeric core. Same math as the Aegis kernels.
   gcc -O2 -o numeric src/aegis/port/numeric.c -lm
   A wasm or CUDA port starts from these loops, not from the JavaScript host. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

double aegis_dot(const double *a, const double *b, int n) {
  double sum = 0;
  for (int i = 0; i < n; i++) sum += a[i] * b[i];
  return sum;
}

void aegis_rmsnorm(const double *x, double *out, int n) {
  double sum = 0;
  for (int i = 0; i < n; i++) sum += x[i] * x[i];
  double scale = 1.0 / sqrt(sum / n + 1e-6);
  for (int i = 0; i < n; i++) out[i] = x[i] * scale;
}

double aegis_gelu(double x) {
  double inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1.0 + tanh(inner));
}

/* One head. q is rows*d, k and v are keys*d, row-major. out is rows*d. */
void aegis_attention(const double *q, const double *k, const double *v,
                     double *out, int rows, int keys, int d) {
  double scale = 1.0 / sqrt((double)d);
  double *scores = malloc((size_t)keys * sizeof(double));
  for (int i = 0; i < rows; i++) {
    double max = -INFINITY;
    for (int j = 0; j < keys; j++) {
      double score = 0;
      for (int t = 0; t < d; t++) score += q[i * d + t] * k[j * d + t];
      scores[j] = score * scale;
      if (scores[j] > max) max = scores[j];
    }
    double sum = 0;
    for (int j = 0; j < keys; j++) {
      scores[j] = exp(scores[j] - max);
      sum += scores[j];
    }
    for (int t = 0; t < d; t++) out[i * d + t] = 0;
    for (int j = 0; j < keys; j++) {
      double p = scores[j] / sum;
      for (int t = 0; t < d; t++) out[i * d + t] += p * v[j * d + t];
    }
  }
  free(scores);
}

int main(void) {
  double a[2] = {1, 0};
  double b[2] = {1, 0};
  double q[4] = {1, 0, 0, 1};
  double k[4] = {1, 0, 0, 1};
  double v[4] = {2, 0, 0, 3};
  double y[4];
  double n[2];
  aegis_attention(q, k, v, y, 2, 2, 2);
  aegis_rmsnorm((double[2]){3, 4}, n, 2);
  printf("%.6f %.6f %.6f %.6f\n", aegis_dot(a, b, 2), y[0], y[1], n[0]);
  return 0;
}
