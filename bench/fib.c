#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int64_t fib(int64_t n) {
  if (n < 2) return n;
  return fib(n - 1) + fib(n - 2);
}

int main(void) {
  const char *env = getenv("N");
  int64_t n = env ? (int64_t)atoll(env) : 0;
  printf("%ld\n", (long)fib(n));
  return 0;
}
