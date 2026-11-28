// M0 smoke test: runtime-compile a Metal kernel, add two buffers, print device limits.
#import <Metal/Metal.h>
#include <cstdio>
int main() { @autoreleasepool {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  if (!dev) { fprintf(stderr, "no Metal device\n"); return 1; }
  printf("device: %s\nmaxBufferLength: %llu\nrecommendedMaxWorkingSetSize: %llu\n",
         dev.name.UTF8String, (unsigned long long)dev.maxBufferLength,
         (unsigned long long)dev.recommendedMaxWorkingSetSize);
  printf("maxThreadsPerThreadgroup: %lu  hasUnifiedMemory: %d\n",
         (unsigned long)dev.maxThreadsPerThreadgroup.width, (int)dev.hasUnifiedMemory);
  NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
    "kernel void add(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],"
    " device float* c [[buffer(2)]], uint i [[thread_position_in_grid]]) { c[i] = a[i] + b[i]; }";
  NSError *err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
  if (!lib) { fprintf(stderr, "compile failed: %s\n", err.localizedDescription.UTF8String); return 1; }
  id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"add"] error:&err];
  const NSUInteger n = 1 << 20;
  id<MTLBuffer> a = [dev newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> b = [dev newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> c = [dev newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
  float *pa = (float*)a.contents, *pb = (float*)b.contents, *pc = (float*)c.contents;
  for (NSUInteger i = 0; i < n; i++) { pa[i] = i; pb[i] = 2.0f * i; }
  id<MTLCommandQueue> q = [dev newCommandQueue];
  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:ps];
  [enc setBuffer:a offset:0 atIndex:0]; [enc setBuffer:b offset:0 atIndex:1]; [enc setBuffer:c offset:0 atIndex:2];
  [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
  [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
  NSUInteger bad = 0;
  for (NSUInteger i = 0; i < n; i++) if (pc[i] != 3.0f * i) bad++;
  printf("threadExecutionWidth: %lu\nadd test: %s (%lu mismatches of %lu)\n",
         (unsigned long)ps.threadExecutionWidth, bad ? "FAIL" : "PASS", (unsigned long)bad, (unsigned long)n);
  return bad ? 1 : 0;
}}
