#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_cpu.h"

#include <stdint.h>
#include <string.h>
#include <unistd.h>

/* Metal device, one command queue, and a pipeline cache keyed by kernel name.
   Weight pointers registered through xae_metal_map_weights become
   newBufferWithBytesNoCopy buffers. Anything else runs on the CPU so a
   missing device, a failed pipeline, or an unmapped pointer cannot copy a
   multi-gigabyte model. */

static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *gPipes;
static NSMutableArray<NSDictionary *> *gMaps;
static NSString *gLibrary;

static int ensure_device(void) {
  if (!gDevice) gDevice = MTLCreateSystemDefaultDevice();
  if (!gDevice) return 0;
  if (!gQueue) gQueue = [gDevice newCommandQueue];
  if (!gPipes) gPipes = [NSMutableDictionary dictionary];
  if (!gMaps) gMaps = [NSMutableArray array];
  return gQueue != nil;
}

int xae_metal_available(void) { return ensure_device(); }

static id<MTLBuffer> mapped_buffer(const void *ptr) {
  if (!ptr) return nil;
  for (NSDictionary *item in gMaps) {
    uintptr_t base = [item[@"base"] unsignedLongValue];
    size_t span = [item[@"span"] unsignedLongValue];
    uintptr_t at = (uintptr_t)ptr;
    if (at >= base && at < base + span) return item[@"buf"];
  }
  return nil;
}

static id<MTLComputePipelineState> pipeline(NSString *name) {
  if (!ensure_device()) return nil;
  id<MTLComputePipelineState> hit = gPipes[name];
  if (hit) return hit;
  if (!gLibrary) {
    NSString *path = NSProcessInfo.processInfo.environment[@"XAE_METAL_LIB"];
    if (!path) path = @"src/xae/hw/infer.metal";
    NSError *readErr = nil;
    gLibrary = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&readErr];
    if (!gLibrary) return nil;
  }
  NSError *err = nil;
  id<MTLLibrary> lib = [gDevice newLibraryWithSource:gLibrary options:nil error:&err];
  if (!lib) return nil;
  id<MTLFunction> fn = [lib newFunctionWithName:name];
  if (!fn) return nil;
  id<MTLComputePipelineState> ps = [gDevice newComputePipelineStateWithFunction:fn error:&err];
  if (!ps) return nil;
  gPipes[name] = ps;
  return ps;
}

int xae_metal_map_weights(const char *path, int pad, void **ptr, size_t *length, size_t *span) {
  int rc = xae_cpu_map(path, pad, ptr, length, span);
  if (rc != 0) return rc;
  if (!ensure_device()) return 0;
  size_t page = (size_t)getpagesize();
  if ((*span % page) != 0) return 0;
  id<MTLBuffer> buf = [gDevice newBufferWithBytesNoCopy:*ptr
                                                 length:*span
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
  if (!buf) return 0;
  [gMaps addObject:@{@"base": @((uintptr_t)*ptr), @"span": @(*span), @"buf": buf}];
  return 0;
}

int xae_metal_unmap_weights(void *ptr, size_t span) {
  uintptr_t base = (uintptr_t)ptr;
  for (NSUInteger i = 0; i < gMaps.count; i++) {
    if ([gMaps[i][@"base"] unsignedLongValue] == base) {
      [gMaps removeObjectAtIndex:i];
      break;
    }
  }
  return xae_cpu_unmap(ptr, span);
}

static int dispatch_gemv(NSString *name, id<MTLBuffer> weights, const float *x, float *out, int rows, int inner) {
  id<MTLComputePipelineState> ps = pipeline(name);
  if (!ps || !weights) return -1;
  int dims[2] = {rows, inner};
  id<MTLBuffer> xb = [gDevice newBufferWithBytes:x length:(NSUInteger)inner * sizeof(float) options:MTLResourceStorageModeShared];
  id<MTLBuffer> yb = [gDevice newBufferWithLength:(NSUInteger)rows * sizeof(float) options:MTLResourceStorageModeShared];
  id<MTLBuffer> db = [gDevice newBufferWithBytes:dims length:sizeof(dims) options:MTLResourceStorageModeShared];
  if (!xb || !yb || !db) return -1;
  id<MTLCommandBuffer> cb = [gQueue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:ps];
  [enc setBuffer:weights offset:0 atIndex:0];
  [enc setBuffer:xb offset:0 atIndex:1];
  [enc setBuffer:yb offset:0 atIndex:2];
  [enc setBuffer:db offset:0 atIndex:3];
  NSUInteger width = ps.threadExecutionWidth > 0 ? ps.threadExecutionWidth : 32;
  if (width > (NSUInteger)rows) width = (NSUInteger)rows;
  [enc dispatchThreads:MTLSizeMake((NSUInteger)rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) return -1;
  memcpy(out, yb.contents, (size_t)rows * sizeof(float));
  return 0;
}

int xae_metal_gemv_f32(const float *a, const float *x, float *out, int rows, int inner) {
  id<MTLBuffer> buf = mapped_buffer(a);
  if (!buf) return xae_cpu_gemv_f32(a, x, out, rows, inner);
  int rc = dispatch_gemv(@"gemv_f32", buf, x, out, rows, inner);
  if (rc != 0) return xae_cpu_gemv_f32(a, x, out, rows, inner);
  return 0;
}

int xae_metal_gemm_f32(const float *a, const float *b, float *out, int rows, int inner, int cols) {
  return xae_cpu_gemm_f32(a, b, out, rows, inner, cols);
}
int xae_metal_gemm_f16(const uint16_t *a, const uint16_t *b, uint16_t *out, int rows, int inner, int cols) {
  return xae_cpu_gemm_f16(a, b, out, rows, inner, cols);
}
int xae_metal_gemv_f16(const uint16_t *a, const uint16_t *x, uint16_t *out, int rows, int inner) {
  return xae_cpu_gemv_f16(a, x, out, rows, inner);
}
int xae_metal_gemv_q8(const void *w, const float *x, float *out, int rows, int inner) {
  id<MTLBuffer> buf = mapped_buffer(w);
  if (!buf) return xae_cpu_gemv_q8(w, x, out, rows, inner);
  int rc = dispatch_gemv(@"gemv_q8", buf, x, out, rows, inner);
  if (rc != 0) return xae_cpu_gemv_q8(w, x, out, rows, inner);
  return 0;
}
int xae_metal_gemv_q4(const void *w, const float *x, float *out, int rows, int inner) {
  id<MTLBuffer> buf = mapped_buffer(w);
  if (!buf) return xae_cpu_gemv_q4(w, x, out, rows, inner);
  int rc = dispatch_gemv(@"gemv_q4", buf, x, out, rows, inner);
  if (rc != 0) return xae_cpu_gemv_q4(w, x, out, rows, inner);
  return 0;
}
int xae_metal_rmsnorm(const float *x, const float *w, float *out, int n, float eps) {
  return xae_cpu_rmsnorm(x, w, out, n, eps);
}
int xae_metal_softmax(const float *x, float *out, int n) { return xae_cpu_softmax(x, out, n); }
int xae_metal_rope(float *x, int heads, int head_dim, int pos, float theta) {
  return xae_cpu_rope(x, heads, head_dim, pos, theta);
}
int xae_metal_silu(const float *x, float *out, int n) { return xae_cpu_silu(x, out, n); }
int xae_metal_gelu(const float *x, float *out, int n) { return xae_cpu_gelu(x, out, n); }
int xae_metal_attention(const float *q, const float *k, const float *v, float *out, int rows, int keys, int d) {
  return xae_cpu_attention(q, k, v, out, rows, keys, d);
}
int xae_metal_kv_attend(float *k_cache, float *v_cache, const float *q, const float *k, const float *v, float *out, int heads, int head_dim, int max_seq, int pos) {
  return xae_cpu_kv_attend(k_cache, v_cache, q, k, v, out, heads, head_dim, max_seq, pos);
}
