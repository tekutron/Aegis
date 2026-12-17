/* Bump heap for records, vectors, and strings. Integers stay in registers.
   A reference is a pointer with bit 54 set. A safe integer never has that
   shape: positives have it clear, negatives sign-extend through it. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#else
#include <sys/sysinfo.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

#define TAG ((int64_t)1 << 54)
#define STR 1
#define VEC 2
#define SEAL 3
#define LIST 4
#define NIL 5
#define SAFE 9007199254740991LL

/* One reserved region. The ceiling is a fraction of the host's RAM.
   Pages are committed with mprotect as values are allocated. */
static void die(const char *msg);

static unsigned char *heap;
static size_t ceiling;
static size_t committed;
static size_t used;

static size_t host_ram(void) {
#ifdef __APPLE__
  uint64_t mem = 0;
  size_t len = sizeof mem;
  if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) != 0 || mem == 0) return 0;
  return (size_t)mem;
#else
  struct sysinfo info;
  if (sysinfo(&info) != 0 || info.totalram == 0) return 0;
  return (size_t)info.totalram * (size_t)info.mem_unit;
#endif
}

static size_t page_size(void) {
  long page = sysconf(_SC_PAGESIZE);
  if (page < 1) return 0;
  return (size_t)page;
}

static void reserve_heap(void) {
  size_t page = page_size();
  size_t ram = host_ram();
  if (page == 0 || ram < page * 2) die("could not read host memory");
  ceiling = (ram / 4) & ~(page - 1);
  if (ceiling < page) die("out of memory");
  void *map = mmap(NULL, ceiling, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (map == MAP_FAILED) die("out of memory");
  heap = map;
  committed = 0;
  used = 0;
}

static void commit_to(size_t need) {
  if (!heap) reserve_heap();
  if (need > ceiling) die("out of memory");
  if (need <= committed) return;
  size_t page = page_size();
  size_t next = (need + page - 1) & ~(page - 1);
  if (next > ceiling) next = ceiling;
  if (next < need) die("out of memory");
  if (mprotect(heap + committed, next - committed, PROT_READ | PROT_WRITE) != 0) die("out of memory");
  committed = next;
}

static void die(const char *msg) {
  fprintf(stderr, "%s\n", msg);
  exit(1);
}

typedef struct {
  int64_t rc;
  size_t size;
} Pre;

typedef struct Free {
  struct Free *next;
  size_t size;
} Free;

static Free *freed;

static int in_heap(void *p) {
  if (!heap || committed <= sizeof(Pre)) return 0;
  unsigned char *c = p;
  return c >= heap + sizeof(Pre) && c < heap + committed;
}

static Pre *pre(void *h) { return ((Pre *)h) - 1; }

static void *bump(size_t bytes) {
  size_t n = (sizeof(Pre) + bytes + 7u) & ~7u;
  Free **link = &freed;
  while (*link) {
    if ((*link)->size == n) {
      Free *block = *link;
      *link = block->next;
      Pre *p = (Pre *)block;
      p->rc = 1;
      p->size = n;
      return p + 1;
    }
    link = &(*link)->next;
  }
  commit_to(used + n);
  Pre *p = (Pre *)(heap + used);
  used += n;
  p->rc = 1;
  p->size = n;
  return p + 1;
}

static int is_ref(int64_t v) { return (v >> 54) == 1; }

static void *raw(int64_t v) { return (void *)(uintptr_t)(v & ~TAG); }

static int64_t tag(void *p) { return (int64_t)(uintptr_t)p | TAG; }

typedef struct {
  int64_t kind;
  int64_t n;
} Head;

static Head *head(int64_t v, int64_t kind) {
  if (!is_ref(v)) die(kind == STR ? "len() expects text, a list, a vector, or a tensor" : "expected a reference");
  Head *h = raw(v);
  if (h->kind != kind) die(kind == STR ? "text index out of range" : kind == VEC ? "vector index out of range" : "'.' expects a seal");
  return h;
}

static int64_t *vec_data(Head *h) { return (int64_t *)(h + 1); }

static char *str_data(Head *h) { return (char *)(h + 1); }

typedef struct {
  const char *name;
  int64_t value;
} Field;

static Field *fields(Head *h) { return (Field *)(h + 1); }

static void release(int64_t v);

static void recycle(void *h) {
  Pre *p = pre(h);
  size_t n = p->size;
  Free *block = (Free *)p;
  block->next = freed;
  block->size = n;
  freed = block;
}

static void release(int64_t v) {
  if (!is_ref(v)) return;
  Head *h = raw(v);
  if (!in_heap(h)) return;
  if (--pre(h)->rc > 0) return;
  if (h->kind == SEAL) {
    Field *fs = fields(h);
    for (int64_t i = 0; i < h->n; i++) release(fs[i].value);
  }
  if (h->kind == LIST) {
    int64_t *data = vec_data(h);
    for (int64_t i = 0; i < h->n; i++) release(data[i]);
  }
  recycle(h);
}

int64_t xaert_retain(int64_t v) {
  if (!is_ref(v)) return v;
  Head *h = raw(v);
  if (!in_heap(h)) return v;
  pre(h)->rc++;
  return v;
}

int64_t xaert_drop(int64_t v) {
  release(v);
  return 0;
}

static int64_t fit128(__int128 v) {
  if (v > SAFE || v < -SAFE) die("integer overflow");
  return (int64_t)v;
}

static int64_t at(int64_t i, int64_t n, const char *msg) {
  if (i < 0) i += n;
  if (i < 0 || i >= n) die(msg);
  return i;
}

static void show(int64_t v, int nested, char *out, size_t cap);

static void append(char *out, size_t cap, const char *s) {
  size_t n = strlen(out);
  size_t m = strlen(s);
  if (n + m + 1 > cap) die("out of memory");
  memcpy(out + n, s, m + 1);
}

static void show(int64_t v, int nested, char *out, size_t cap) {
  out[0] = 0;
  if (!is_ref(v)) {
    snprintf(out, cap, "%ld", (long)v);
    return;
  }
  Head *h = raw(v);
  if (h->kind == STR) {
    if (nested) append(out, cap, "\"");
    append(out, cap, str_data(h));
    if (nested) append(out, cap, "\"");
    return;
  }
  if (h->kind == VEC) {
    append(out, cap, "vec [");
    int64_t *data = vec_data(h);
    char num[64];
    for (int64_t i = 0; i < h->n; i++) {
      if (i) append(out, cap, ", ");
      snprintf(num, sizeof num, "%ld", (long)data[i]);
      append(out, cap, num);
    }
    append(out, cap, "]");
    return;
  }
  if (h->kind == NIL) {
    append(out, cap, "null");
    return;
  }
  if (h->kind == LIST) {
    append(out, cap, "[");
    int64_t *data = vec_data(h);
    char nested_buf[1024];
    for (int64_t i = 0; i < h->n; i++) {
      if (i) append(out, cap, ", ");
      show(data[i], 1, nested_buf, sizeof nested_buf);
      append(out, cap, nested_buf);
    }
    append(out, cap, "]");
    return;
  }
  if (h->kind == SEAL) {
    append(out, cap, "seal {");
    Field *fs = fields(h);
    char nested_buf[1024];
    for (int64_t i = 0; i < h->n; i++) {
      if (i) append(out, cap, ", ");
      append(out, cap, fs[i].name);
      append(out, cap, ": ");
      show(fs[i].value, 1, nested_buf, sizeof nested_buf);
      append(out, cap, nested_buf);
    }
    append(out, cap, "}");
    return;
  }
  die("expected a reference");
}

void xaert_fail(int64_t v) {
  char buf[4096];
  show(v, 0, buf, sizeof buf);
  fprintf(stderr, "%s\n", buf);
  exit(1);
}

int64_t xaert_say(int64_t v) {
  char buf[4096];
  show(v, 0, buf, sizeof buf);
  puts(buf);
  return 0;
}

int64_t xaert_len(int64_t v) {
  if (!is_ref(v)) die("len() expects text, a list, a vector, or a tensor");
  Head *h = raw(v);
  if (h->kind != STR && h->kind != VEC && h->kind != LIST) die("len() expects text, a list, a vector, or a tensor");
  return h->n;
}

static int seqlen(unsigned char b);

int64_t xaert_index(int64_t obj, int64_t i) {
  if (!is_ref(obj)) die("only text and lists can be indexed");
  Head *h = raw(obj);
  if (h->kind == VEC) {
    int64_t slot = at(i, h->n, "vector index out of range");
    return vec_data(h)[slot];
  }
  if (h->kind == LIST) {
    int64_t slot = at(i, h->n, "list index out of range");
    return vec_data(h)[slot];
  }
  if (h->kind == STR) {
    int64_t slot = at(i, h->n, "text index out of range");
    const char *p = str_data(h);
    for (int64_t k = 0; k < slot; k++) p += seqlen((unsigned char)*p);
    int len = seqlen((unsigned char)*p);
    Head *one = bump(sizeof(Head) + (size_t)len + 1);
    one->kind = STR;
    one->n = 1;
    memcpy(str_data(one), p, (size_t)len);
    str_data(one)[len] = 0;
    return tag(one);
  }
  if (h->kind == SEAL) die("sealed records use .field, not an index");
  die("only text and lists can be indexed");
}

int64_t xaert_set_index(int64_t obj, int64_t i, int64_t value) {
  if (!is_ref(obj)) die("only lists can be updated by index");
  Head *h = raw(obj);
  if (h->kind == LIST) {
    int64_t slot = at(i, h->n, "list index out of range");
    int64_t *data = vec_data(h);
    int64_t next = is_ref(value) ? value : fit128(value);
    release(data[slot]);
    data[slot] = xaert_retain(next);
    return 0;
  }
  if (h->kind != VEC) die("only lists can be updated by index");
  if (is_ref(value)) die("vector slots hold numbers");
  int64_t slot = at(i, h->n, "vector index out of range");
  vec_data(h)[slot] = fit128(value);
  return 0;
}

int64_t xaert_list_new(int64_t n) {
  if (n < 0 || n > 100000) die("list is too large");
  Head *h = bump(sizeof(Head) + (size_t)n * sizeof(int64_t));
  h->kind = LIST;
  h->n = n;
  memset(vec_data(h), 0, (size_t)n * sizeof(int64_t));
  return tag(h);
}

int64_t xaert_list_set(int64_t obj, int64_t i, int64_t value) {
  if (!is_ref(obj)) die("only lists can be updated by index");
  Head *h = raw(obj);
  if (h->kind != LIST) die("only lists can be updated by index");
  if (i < 0 || i >= h->n) die("list index out of range");
  int64_t *data = vec_data(h);
  int64_t next = is_ref(value) ? value : fit128(value);
  release(data[i]);
  data[i] = next;
  return obj;
}

int64_t xaert_vec_new(int64_t n) {
  if (n < 0 || n > 100000) die("vector is too large");
  Head *h = bump(sizeof(Head) + (size_t)n * sizeof(int64_t));
  h->kind = VEC;
  h->n = n;
  memset(vec_data(h), 0, (size_t)n * sizeof(int64_t));
  return tag(h);
}

int64_t xaert_vec_set(int64_t obj, int64_t i, int64_t value) {
  Head *h = head(obj, VEC);
  if (is_ref(value)) die("vec expects numbers");
  if (i < 0 || i >= h->n) die("vector index out of range");
  vec_data(h)[i] = fit128(value);
  return obj;
}

int64_t xaert_seal_new(int64_t n) {
  if (n < 0 || n > 256) die("seal is too large");
  Head *h = bump(sizeof(Head) + (size_t)n * sizeof(Field));
  h->kind = SEAL;
  h->n = n;
  return tag(h);
}

int64_t xaert_seal_put(int64_t obj, int64_t i, const char *name, int64_t value) {
  Head *h = head(obj, SEAL);
  if (i < 0 || i >= h->n) die("no field on this seal");
  release(fields(h)[i].value);
  fields(h)[i].name = name;
  fields(h)[i].value = xaert_retain(value);
  return obj;
}

int64_t xaert_field(int64_t obj, const char *name) {
  if (!is_ref(obj) || ((Head *)raw(obj))->kind != SEAL) die("'.' expects a seal");
  Head *h = raw(obj);
  Field *fs = fields(h);
  for (int64_t i = 0; i < h->n; i++) {
    if (strcmp(fs[i].name, name) == 0) return fs[i].value;
  }
  char buf[128];
  snprintf(buf, sizeof buf, "no field '%s' on this seal", name);
  die(buf);
  return 0;
}

int64_t xaert_set_field(int64_t obj, const char *name, int64_t value) {
  if (!is_ref(obj) || ((Head *)raw(obj))->kind != SEAL) die("'.' expects a seal");
  Head *h = raw(obj);
  Field *fs = fields(h);
  for (int64_t i = 0; i < h->n; i++) {
    if (strcmp(fs[i].name, name) == 0) {
      release(fs[i].value);
      fs[i].value = xaert_retain(value);
      return 0;
    }
  }
  char buf[160];
  snprintf(buf, sizeof buf, "can't add '%s' — the seal is closed", name);
  die(buf);
  return 0;
}

static int seqlen(unsigned char b) {
  if (b < 0x80) return 1;
  if ((b & 0xe0) == 0xc0) return 2;
  if ((b & 0xf0) == 0xe0) return 3;
  return 4;
}

static int64_t code_points(const char *s, size_t n) {
  int64_t count = 0;
  for (size_t i = 0; i < n; ) {
    int step = seqlen((unsigned char)s[i]);
    if (i + (size_t)step > n) break;
    i += (size_t)step;
    count++;
  }
  return count;
}

static int64_t fresh_str(const char *s, size_t n) {
  Head *h = bump(sizeof(Head) + n + 1);
  h->kind = STR;
  h->n = code_points(s, n);
  memcpy(str_data(h), s, n);
  str_data(h)[n] = 0;
  return tag(h);
}

int64_t xaert_concat(int64_t a, int64_t b) {
  char left[2048], right[2048], both[4096];
  show(a, 0, left, sizeof left);
  show(b, 0, right, sizeof right);
  snprintf(both, sizeof both, "%s%s", left, right);
  return fresh_str(both, strlen(both));
}

static int64_t vop(int64_t a, int64_t b, int op) {
  int a_vec = is_ref(a) && ((Head *)raw(a))->kind == VEC;
  int b_vec = is_ref(b) && ((Head *)raw(b))->kind == VEC;
  if (a_vec && b_vec) {
    Head *ha = raw(a);
    Head *hb = raw(b);
    if (op == 3) die("divide a vector by a number");
    if (ha->n != hb->n) die("vector lengths differ");
    int64_t out = xaert_vec_new(ha->n);
    Head *ho = raw(out);
    for (int64_t i = 0; i < ha->n; i++) {
      int64_t x = vec_data(ha)[i];
      int64_t y = vec_data(hb)[i];
      __int128 z = op == 0 ? (__int128)x + y : op == 1 ? (__int128)x - y : (__int128)x * y;
      vec_data(ho)[i] = fit128(z);
    }
    return out;
  }
  if (a_vec && !is_ref(b)) {
    if (op == 3 && b == 0) die("division by zero");
    Head *ha = raw(a);
    int64_t out = xaert_vec_new(ha->n);
    Head *ho = raw(out);
    for (int64_t i = 0; i < ha->n; i++) {
      int64_t x = vec_data(ha)[i];
      __int128 z = op == 0 ? (__int128)x + b : op == 1 ? (__int128)x - b : op == 2 ? (__int128)x * b : x / b;
      vec_data(ho)[i] = fit128(z);
    }
    return out;
  }
  if (!is_ref(a) && b_vec && op != 3) {
    Head *hb = raw(b);
    int64_t out = xaert_vec_new(hb->n);
    Head *ho = raw(out);
    for (int64_t i = 0; i < hb->n; i++) {
      int64_t y = vec_data(hb)[i];
      __int128 z = op == 0 ? (__int128)a + y : op == 1 ? (__int128)a - y : (__int128)a * y;
      vec_data(ho)[i] = fit128(z);
    }
    return out;
  }
  die(op == 0 ? "can't add those values" : "expects numbers");
  return 0;
}

int64_t xaert_vadd(int64_t a, int64_t b) { return vop(a, b, 0); }
int64_t xaert_vsub(int64_t a, int64_t b) { return vop(a, b, 1); }
int64_t xaert_vmul(int64_t a, int64_t b) { return vop(a, b, 2); }
int64_t xaert_vdiv(int64_t a, int64_t b) { return vop(a, b, 3); }

int64_t xaert_eq(int64_t a, int64_t b) {
  if (!is_ref(a) && !is_ref(b)) return a == b;
  if (!is_ref(a) || !is_ref(b)) return 0;
  Head *ha = raw(a);
  Head *hb = raw(b);
  if (ha->kind != hb->kind || ha->n != hb->n) return 0;
  if (ha->kind == STR) return strcmp(str_data(ha), str_data(hb)) == 0;
  if (ha->kind == VEC) {
    for (int64_t i = 0; i < ha->n; i++) if (vec_data(ha)[i] != vec_data(hb)[i]) return 0;
    return 1;
  }
  if (ha->kind == NIL) return 1;
  if (ha->kind == LIST) {
    for (int64_t i = 0; i < ha->n; i++) if (!xaert_eq(vec_data(ha)[i], vec_data(hb)[i])) return 0;
    return 1;
  }
  Field *fa = fields(ha);
  Field *fb = fields(hb);
  for (int64_t i = 0; i < ha->n; i++) {
    if (strcmp(fa[i].name, fb[i].name) != 0 || !xaert_eq(fa[i].value, fb[i].value)) return 0;
  }
  return 1;
}

int64_t xaert_mem(int64_t n) {
  if (n <= 0) die("out of memory");
  unsigned char *p = bump((size_t)n);
  memset(p, 0, (size_t)n);
  return (int64_t)(uintptr_t)p;
}

int64_t xaert_touch(int64_t n) {
  if (n <= 0) die("out of memory");
  unsigned char *p = bump((size_t)n);
  p[0] = 1;
  p[n - 1] = 1;
  return 1;
}

int64_t xaert_syscall(int64_t op) {
  if (op != 0) die("syscall op is outside this host");
  return (int64_t)getpid();
}

int64_t xaert_libcall(int64_t op) {
  if (op != 0) die("libcall op is outside this host");
  return (int64_t)getpid();
}

int64_t xaert_simd(int64_t a, int64_t b) {
#if defined(__aarch64__)
  int64x1_t sum = vadd_s64((int64x1_t){a}, (int64x1_t){b});
  return vget_lane_s64(sum, 0);
#elif defined(__SSE2__)
  __m128i sum = _mm_add_epi64(_mm_set_epi64x(0, a), _mm_set_epi64x(0, b));
  return (int64_t)_mm_cvtsi128_si64(sum);
#else
  return a + b;
#endif
}

int64_t xaert_gpu(int64_t op) {
  if (op != 0) die("gpu op is outside this host");
  return 0;
}

int64_t xaert_devmap(int64_t op) {
  if (op != 0) die("devmap op is outside this host");
  size_t page = page_size();
  if (page == 0) die("out of memory");
  void *p = mmap(NULL, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) die("out of memory");
  ((unsigned char *)p)[0] = 1;
  if (munmap(p, page) != 0) die("out of memory");
  return 1;
}

int64_t xaert_layer(int64_t n) {
  if (n < 0 || n > 6) return -1;
  return n;
}
