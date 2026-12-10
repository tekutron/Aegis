#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int64_t sum(int64_t n) {
  int64_t s = 0;
  for (int64_t i = 0; i < n; i++) s += i;
  return s;
}

int main(void) {
  const char *env = getenv("N");
  int64_t n = env ? (int64_t)atoll(env) : 0;
  printf("%ld\n", (long)sum(n));
  return 0;
}
