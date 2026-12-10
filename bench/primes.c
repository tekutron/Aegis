#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int64_t primes(int64_t n) {
  int64_t c = 0;
  for (int64_t i = 2; i < n; i++) {
    int64_t p = 1;
    int64_t d = 2;
    while (p && d * d <= i) {
      if (i % d == 0) p = 0;
      else d++;
    }
    if (p) c++;
  }
  return c;
}

int main(void) {
  const char *env = getenv("N");
  int64_t n = env ? (int64_t)atoll(env) : 0;
  printf("%ld\n", (long)primes(n));
  return 0;
}
