#include <stdint.h>
#include <stdlib.h>

int64_t readn(void) {
  const char *s = getenv("N");
  return s ? (int64_t)atoll(s) : 0;
}
