#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Times one compiled Xae function. Process startup is outside the clock.
   Build with -DXAE_FN=xae_sum (or xae_primes, xae_fib). */

extern int64_t XAE_FN(int64_t n);

int main(void) {
  const char *ns = getenv("N");
  const char *rs = getenv("REPS");
  int64_t n = ns ? (int64_t)atoll(ns) : 0;
  int reps = rs ? atoi(rs) : 1;
  if (reps < 1) reps = 1;
  volatile int64_t r = XAE_FN(n > 2 ? 2 : n);
  struct timespec a, b;
  clock_gettime(CLOCK_MONOTONIC, &a);
  for (int i = 0; i < reps; i++) r = XAE_FN(n);
  clock_gettime(CLOCK_MONOTONIC, &b);
  double ms = ((double)(b.tv_sec - a.tv_sec) * 1e9 + (double)(b.tv_nsec - a.tv_nsec)) / 1e6 / (double)reps;
  printf("%lld %.6f\n", (long long)r, ms);
  return r == r ? 0 : 1;
}
