// aer-metal: single-GPU complex64 statevector on Apple Metal.
// Host-side gate dispatch follows Qiskit Aer's QubitVectorThrust
// (src/simulators/statevector/qubitvector_thrust.hpp, Apache-2.0,
// (C) Copyright IBM 2018-2020). Modified: Metal/Objective-C++ host code.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
extern "C" void *objc_autoreleasePoolPush(void);
extern "C" void objc_autoreleasePoolPop(void *);

#include "metal_state.h"
#include "kernels_src.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace aer_metal {

namespace {

constexpr int MAX_REG_K = 5;     // register kernels mat_reg1..5
constexpr int MAX_CACHED_K = 10; // threadgroup-cache kernel (1024 threads)
constexpr int FLUSH_EVERY = 256; // dispatches per command buffer

struct Context {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> lib = nil;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pso;
  std::mutex mu;
  // The one state that may hold an open (uncommitted) command buffer. A queue
  // allows only a bounded number of uncompleted command buffers (64 by
  // default); with many live states (shot branching) each holding an open one,
  // [queue commandBuffer] blocked forever. Starting to encode on another state
  // commits this one's work first.
  void *active = nullptr;

  static Context &get() {
    static Context *ctx = new Context();  // never destroyed (process lifetime)
    return *ctx;
  }

  Context() {
    @autoreleasepool {
      dev = MTLCreateSystemDefaultDevice();
      if (!dev) throw std::runtime_error("aer_metal: no Metal device");
      queue = [dev newCommandQueue];
      MTLCompileOptions *opts = [MTLCompileOptions new];
      // IEEE-safe math: we already lose precision by being float32 only.
      if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
      } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
      }
      NSError *err = nil;
      NSString *src = [NSString stringWithUTF8String:AER_METAL_KERNEL_SRC];
      lib = [dev newLibraryWithSource:src options:opts error:&err];
      if (!lib)
        throw std::runtime_error(std::string("aer_metal: kernel compile failed: ") +
                                 err.localizedDescription.UTF8String);
    }
  }

  id<MTLComputePipelineState> pipeline(const std::string &name) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = pso.find(name);
    if (it != pso.end()) return it->second;
    @autoreleasepool {
      id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
      if (!fn) throw std::runtime_error("aer_metal: no kernel " + name);
      NSError *err = nil;
      id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
      if (!p)
        throw std::runtime_error("aer_metal: pipeline " + name + ": " +
                                 err.localizedDescription.UTF8String);
      pso[name] = p;
      return p;
    }
  }
};

// The Python thread has no autorelease pool: anything Metal autoreleases
// (command buffers, encoders, and the buffers they retain) would only be freed
// at thread exit. Every public entry point therefore runs inside a pool.
struct ARPool {
  void *p;
  ARPool() : p(objc_autoreleasePoolPush()) {}
  ~ARPool() { objc_autoreleasePoolPop(p); }
};

uint32_t floor_pow2(uint64_t x) {
  uint32_t r = 1;
  while ((uint64_t)r * 2 <= x) r *= 2;
  return r;
}

}  // namespace

DeviceInfo device_info() {
  ARPool arp_;
  Context &c = Context::get();
  return {c.dev.name.UTF8String, (uint64_t)c.dev.maxBufferLength,
          (uint64_t)c.dev.recommendedMaxWorkingSetSize};
}

uint64_t allocated_bytes() {
  ARPool arp_;
  return (uint64_t)Context::get().dev.currentAllocatedSize;
}

struct StateVector::Impl {
  Context &ctx;
  id<MTLBuffer> buf = nil;
  id<MTLCommandBuffer> cb = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  id<MTLCommandBuffer> last = nil;
  int pending = 0;

  Impl() : ctx(Context::get()) {}

  id<MTLComputeCommandEncoder> encoder() {
    if (!enc) {
      if (ctx.active && ctx.active != this) static_cast<Impl *>(ctx.active)->flush();
      ctx.active = this;
      // no autorelease pool on the Python thread: drain ours so command buffers
      // (which retain the state buffer) are freed once completed
      @autoreleasepool {
        cb = [ctx.queue commandBuffer];
        enc = [cb computeCommandEncoder];  // serial dispatch: in-order, hazards tracked
      }
    }
    return enc;
  }

  // Metal autoreleases command buffers inside commit / waitUntilCompleted; the
  // Python thread has no autorelease pool, so without these pools every command
  // buffer (and every buffer it references) leaked (measured: 4 MiB per
  // probabilities() call).
  void flush() {
    if (ctx.active == this) ctx.active = nullptr;
    if (!enc) return;
    @autoreleasepool {
      [enc endEncoding];
      [cb commit];
      last = cb;
      enc = nil;
      cb = nil;
    }
    pending = 0;
  }

  void sync() {
    flush();
    std::string err;
    @autoreleasepool {
      if (last) {
        [last waitUntilCompleted];
        if (last.status == MTLCommandBufferStatusError)
          err = last.error ? last.error.localizedDescription.UTF8String : "unknown";
        last = nil;
      }
    }
    if (!err.empty()) throw std::runtime_error("aer_metal: GPU command buffer failed: " + err);
  }

  // Bind small data inline, larger data through a fresh shared buffer (the
  // command buffer retains it until completion).
  void bind_data(id<MTLComputeCommandEncoder> e, const void *p, size_t bytes, int index) {
    if (bytes <= 4096) {
      [e setBytes:p length:bytes atIndex:index];
    } else {
      id<MTLBuffer> b = [ctx.dev newBufferWithBytes:p length:bytes
                                            options:MTLResourceStorageModeShared];
      [e setBuffer:b offset:0 atIndex:index];
    }
  }

  void dispatch(id<MTLComputePipelineState> p, uint64_t nthreads, uint32_t tg) {
    id<MTLComputeCommandEncoder> e = encoder();
    [e setComputePipelineState:p];
    MTLSize grid = nthreads <= (1ull << 30) ? MTLSizeMake(nthreads, 1, 1)
                                            : MTLSizeMake(1ull << 30, nthreads >> 30, 1);
    tg = (uint32_t)std::min<uint64_t>(tg, nthreads);
    [e dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    if (++pending >= FLUSH_EVERY) flush();
  }

  uint32_t default_tg(id<MTLComputePipelineState> p) {
    return floor_pow2(std::min<NSUInteger>(256, p.maxTotalThreadsPerThreadgroup));
  }
};

StateVector::StateVector(uint32_t num_qubits) : impl_(new Impl()), n_(num_qubits) {
  ARPool arp_;
  if (num_qubits == 0 || num_qubits > 40)
    throw std::invalid_argument("aer_metal: num_qubits must be in 1..40");
  uint64_t bytes = sizeof(cfloat) << num_qubits;
  if (bytes > impl_->ctx.dev.maxBufferLength)
    throw std::runtime_error("aer_metal: state of " + std::to_string(num_qubits) +
                             " qubits exceeds maxBufferLength");
  impl_->buf = [impl_->ctx.dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!impl_->buf) throw std::runtime_error("aer_metal: buffer allocation failed");
  set_basis(0);
}

StateVector::~StateVector() {
  try {
    impl_->sync();
  } catch (...) {
  }
  // Without this the driver frees the pages lazily (seconds later), so a new
  // large state allocated right after this one is released would briefly
  // need 2x memory (measured: 29 q peak footprint 8.2 GiB instead of 4.2).
  @autoreleasepool {
    [impl_->buf setPurgeableState:MTLPurgeableStateEmpty];
    impl_->buf = nil;
  }
}

// --- helpers ---------------------------------------------------------------

static void check_qubits(uint32_t n, const reg_t &targets, const reg_t &controls) {
  std::vector<uint32_t> all(targets);
  all.insert(all.end(), controls.begin(), controls.end());
  for (auto q : all)
    if (q >= n) throw std::invalid_argument("aer_metal: qubit index out of range");
  std::sort(all.begin(), all.end());
  if (std::adjacent_find(all.begin(), all.end()) != all.end())
    throw std::invalid_argument("aer_metal: duplicate qubit");
  if (all.size() > (size_t)MAX_SORTED || targets.size() > (size_t)MAX_TARGETS)
    throw std::invalid_argument("aer_metal: too many qubits in one operation");
}

static Params make_params(const reg_t &targets, const reg_t &controls) {
  Params p;
  std::memset(&p, 0, sizeof(p));
  std::vector<uint32_t> all(targets);
  all.insert(all.end(), controls.begin(), controls.end());
  std::sort(all.begin(), all.end());
  p.nsorted = (uint32_t)all.size();
  for (size_t i = 0; i < all.size(); i++) p.sorted[i] = all[i];
  p.K = (uint32_t)targets.size();
  for (size_t b = 0; b < targets.size(); b++) p.qbit[b] = 1ull << targets[b];
  for (auto c : controls) p.cmask |= 1ull << c;
  return p;
}

// --- state management --------------------------------------------------------

void StateVector::set_basis(uint64_t k) {
  ARPool arp_;
  if (k >= size()) throw std::invalid_argument("aer_metal: basis index out of range");
  auto p = impl_->ctx.pipeline("set_basis");
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&k length:sizeof(k) atIndex:1];
  impl_->dispatch(p, size(), impl_->default_tg(p));
}

void StateVector::set_state(const cfloat *data, uint64_t len) {
  ARPool arp_;
  if (len != size()) throw std::invalid_argument("aer_metal: state length mismatch");
  impl_->sync();
  std::memcpy(impl_->buf.contents, data, len * sizeof(cfloat));
}

void StateVector::set_state(const cdouble *data, uint64_t len) {
  ARPool arp_;
  if (len != size()) throw std::invalid_argument("aer_metal: state length mismatch");
  impl_->sync();
  cfloat *d = (cfloat *)impl_->buf.contents;
  for (uint64_t i = 0; i < len; i++) d[i] = cfloat((float)data[i].real(), (float)data[i].imag());
}

void StateVector::get_state(cfloat *out) {
  ARPool arp_;
  impl_->sync();
  std::memcpy(out, impl_->buf.contents, size() * sizeof(cfloat));
}

const cfloat *StateVector::data_ptr() {
  ARPool arp_;
  impl_->sync();
  return (const cfloat *)impl_->buf.contents;
}

void StateVector::flush() {
  ARPool arp_;
  impl_->flush();
}
void StateVector::synchronize() {
  ARPool arp_;
  impl_->sync();
}

// --- gates -------------------------------------------------------------------

void StateVector::apply_matrix(const reg_t &qubits, const cdouble *mat, const reg_t &controls) {
  ARPool arp_;
  check_qubits(n_, qubits, controls);
  const uint32_t K = (uint32_t)qubits.size();
  if (K == 0) {  // global phase / scalar
    apply_diagonal(qubits, mat);
    return;
  }
  if (K > (uint32_t)MAX_CACHED_K)
    throw std::invalid_argument("aer_metal: dense matrices on more than 10 qubits not supported");
  const uint64_t D = 1ull << K;
  Params prm = make_params(qubits, controls);
  const uint64_t groups = 1ull << (n_ - prm.nsorted);
  std::vector<cfloat> m(D * D);
  if (K <= (uint32_t)MAX_REG_K) {
    for (uint64_t i = 0; i < D * D; i++) m[i] = cfloat((float)mat[i].real(), (float)mat[i].imag());
    auto p = impl_->ctx.pipeline("mat_reg" + std::to_string(K));
    id<MTLComputeCommandEncoder> e = impl_->encoder();
    [e setBuffer:impl_->buf offset:0 atIndex:0];
    [e setBytes:&prm length:sizeof(prm) atIndex:1];
    impl_->bind_data(e, m.data(), m.size() * sizeof(cfloat), 2);
    impl_->dispatch(p, groups, impl_->default_tg(p));
  } else {
    // column-major for the cached kernel
    for (uint64_t r = 0; r < D; r++)
      for (uint64_t c = 0; c < D; c++)
        m[r + D * c] = cfloat((float)mat[r * D + c].real(), (float)mat[r * D + c].imag());
    auto p = impl_->ctx.pipeline("mat_cached");
    const uint64_t nthreads = groups * D;
    uint32_t tg = floor_pow2(std::min<uint64_t>({1024, p.maxTotalThreadsPerThreadgroup, nthreads}));
    if (tg < D) throw std::runtime_error("aer_metal: threadgroup too small for mat_cached");
    id<MTLComputeCommandEncoder> e = impl_->encoder();
    [e setBuffer:impl_->buf offset:0 atIndex:0];
    [e setBytes:&prm length:sizeof(prm) atIndex:1];
    impl_->bind_data(e, m.data(), m.size() * sizeof(cfloat), 2);
    impl_->dispatch(p, nthreads, tg);
  }
}

void StateVector::apply_diagonal(const reg_t &qubits, const cdouble *diag) {
  ARPool arp_;
  check_qubits(n_, qubits, {});
  const uint32_t K = (uint32_t)qubits.size();
  if (K > 16) throw std::invalid_argument("aer_metal: diagonal on more than 16 qubits not supported");
  Params prm = make_params(qubits, {});
  std::vector<cfloat> d(1ull << K);
  for (size_t i = 0; i < d.size(); i++) d[i] = cfloat((float)diag[i].real(), (float)diag[i].imag());
  auto p = impl_->ctx.pipeline("diag");
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&prm length:sizeof(prm) atIndex:1];
  impl_->bind_data(e, d.data(), d.size() * sizeof(cfloat), 2);
  impl_->dispatch(p, size(), impl_->default_tg(p));
}

void StateVector::apply_mcphase(const reg_t &qubits, cdouble phase) {
  ARPool arp_;
  check_qubits(n_, qubits, {});
  if (qubits.empty()) throw std::invalid_argument("aer_metal: mcphase needs qubits");
  Params prm = make_params({}, qubits);  // all bits as "controls" -> cmask
  cfloat ph((float)phase.real(), (float)phase.imag());
  auto p = impl_->ctx.pipeline("mcphase");
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&prm length:sizeof(prm) atIndex:1];
  [e setBytes:&ph length:sizeof(ph) atIndex:2];
  impl_->dispatch(p, 1ull << (n_ - prm.nsorted), impl_->default_tg(p));
}

void StateVector::apply_mcx(const reg_t &controls, uint32_t target) {
  ARPool arp_;
  check_qubits(n_, {target}, controls);
  Params prm = make_params({target}, controls);
  prm.qbit[0] = 0;
  prm.qbit[1] = 1ull << target;
  auto p = impl_->ctx.pipeline("swap2");
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&prm length:sizeof(prm) atIndex:1];
  impl_->dispatch(p, 1ull << (n_ - prm.nsorted), impl_->default_tg(p));
}

void StateVector::apply_mcswap(const reg_t &controls, uint32_t q0, uint32_t q1) {
  ARPool arp_;
  check_qubits(n_, {q0, q1}, controls);
  Params prm = make_params({q0, q1}, controls);
  prm.qbit[0] = 1ull << q0;
  prm.qbit[1] = 1ull << q1;
  auto p = impl_->ctx.pipeline("swap2");
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&prm length:sizeof(prm) atIndex:1];
  impl_->dispatch(p, 1ull << (n_ - prm.nsorted), impl_->default_tg(p));
}

void StateVector::apply_permutation(const reg_t &qubits,
                                    const std::vector<std::pair<uint32_t, uint32_t>> &pairs) {
  ARPool arp_;
  check_qubits(n_, qubits, {});
  const uint64_t D = 1ull << qubits.size();
  std::vector<uint32_t> flat;
  flat.reserve(pairs.size() * 2);
  for (auto &pr : pairs) {
    if (pr.first >= D || pr.second >= D)
      throw std::invalid_argument("aer_metal: permutation index out of range");
    flat.push_back(pr.first);
    flat.push_back(pr.second);
  }
  if (flat.empty()) return;
  Params prm = make_params(qubits, {});
  prm.L = pairs.size();
  auto p = impl_->ctx.pipeline("permute");
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&prm length:sizeof(prm) atIndex:1];
  impl_->bind_data(e, flat.data(), flat.size() * sizeof(uint32_t), 2);
  impl_->dispatch(p, 1ull << (n_ - prm.nsorted), impl_->default_tg(p));
}

void StateVector::initialize_component(const reg_t &qubits, const cdouble *state) {
  ARPool arp_;
  check_qubits(n_, qubits, {});
  if (qubits.size() > 20) throw std::invalid_argument("aer_metal: initialize_component too large");
  Params prm = make_params(qubits, {});
  std::vector<cfloat> s(1ull << qubits.size());
  for (size_t i = 0; i < s.size(); i++) s[i] = cfloat((float)state[i].real(), (float)state[i].imag());
  auto p = impl_->ctx.pipeline("init_component");
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&prm length:sizeof(prm) atIndex:1];
  impl_->bind_data(e, s.data(), s.size() * sizeof(cfloat), 2);
  impl_->dispatch(p, 1ull << (n_ - prm.nsorted), impl_->default_tg(p));
}

void StateVector::apply_block(const reg_t &local, const uint32_t *recs, uint64_t nrecs,
                              const cdouble *data, uint64_t ndata) {
  ARPool arp_;
  const uint32_t B = (uint32_t)local.size();
  if (B == 0 || B > (uint32_t)BLOCK_MAX_BITS || B > n_)
    throw std::invalid_argument("aer_metal: block needs 1..12 local qubits (<= num_qubits)");
  check_qubits(n_, local, {});
  for (size_t i = 1; i < local.size(); i++)
    if (local[i] <= local[i - 1]) throw std::invalid_argument("aer_metal: block qubits must ascend");
  if (nrecs == 0) return;
  // validate records so a bad record cannot index outside threadgroup memory
  const uint32_t N = 1u << B;
  uint64_t local_mask = 0;
  for (auto q : local) local_mask |= 1ull << q;
  for (uint64_t g = 0; g < nrecs; g++) {
    const uint32_t *r = recs + BREC * g;
    uint32_t type = r[0], k = r[1], nins = r[2];
    if (type == 4) {  // phase sum + continuation records
      uint64_t ncont = (k + 7) / 8;
      if (k == 0 || k > 4096 || g + ncont > nrecs - 1 || r[4] || r[5])
        throw std::invalid_argument("aer_metal: bad block record (phase sum)");
      const uint32_t *tm = r + BREC;
      for (uint32_t t = 0; t < k; t++) {
        uint64_t nm = (uint64_t)tm[4 * t + 1] | ((uint64_t)tm[4 * t + 2] << 32);
        if (tm[4 * t] >= N || (nm >> n_) || (nm & local_mask))
          throw std::invalid_argument("aer_metal: bad block record (phase term)");
      }
      g += ncont;
      continue;
    }
    if (type > 3 || nins > 16 || nins > B || r[3] >= N)
      throw std::invalid_argument("aer_metal: bad block record");
    {
      uint64_t nm = (uint64_t)r[4] | ((uint64_t)r[5] << 32);
      if ((nm >> n_) || (nm & local_mask))
        throw std::invalid_argument("aer_metal: bad block record (non-local mask)");
    }
    for (uint32_t i = 0; i < nins; i++)
      if (r[16 + i] >= B || (i && r[16 + i] <= r[15 + i]))
        throw std::invalid_argument("aer_metal: bad block record (ins)");
    uint64_t need = 0;
    if (type == 0) {
      if (k < 1 || k > 5) throw std::invalid_argument("aer_metal: bad block record (k)");
      for (uint32_t b = 0; b < k; b++)
        if (r[8 + b] >= B) throw std::invalid_argument("aer_metal: bad block record (pos)");
      need = 1ull << (2 * k);
    } else if (type == 1) {
      if (k > 8) throw std::invalid_argument("aer_metal: bad block record (k)");
      for (uint32_t b = 0; b < k; b++) {
        uint32_t c = r[8 + b];
        if ((c & 0x100u) ? (c & 0xffu) >= n_ : c >= B)
          throw std::invalid_argument("aer_metal: bad block record (diag pos)");
      }
      need = 1ull << k;
    } else if (type == 2) {
      need = 1;
    } else {
      if ((r[7] & 0xffffu) >= N || (r[7] >> 16) >= N)
        throw std::invalid_argument("aer_metal: bad block record (swap)");
    }
    if ((uint64_t)r[6] + need > ndata) throw std::invalid_argument("aer_metal: block data too short");
  }
  BParams bp;
  std::memset(&bp, 0, sizeof(bp));
  bp.B = B;
  bp.ngates = (uint32_t)nrecs;
  bp.nsorted = B;
  for (uint32_t b = 0; b < B; b++) bp.sorted[b] = local[b];
  for (uint32_t j = 0; j < 64; j++) {
    for (uint32_t b = 0; b < 6 && b < B; b++)
      if ((j >> b) & 1) bp.off_lo[j] |= 1ull << local[b];
    for (uint32_t b = 6; b < 12 && b < B; b++)
      if ((j >> (b - 6)) & 1) bp.off_hi[j] |= 1ull << local[b];
  }
  std::vector<cfloat> d(std::max<uint64_t>(ndata, 1));
  for (uint64_t i = 0; i < ndata; i++) d[i] = cfloat((float)data[i].real(), (float)data[i].imag());
  auto p = impl_->ctx.pipeline("block_apply");
  uint32_t tg = floor_pow2(std::min<uint64_t>({(uint64_t)block_threads_, p.maxTotalThreadsPerThreadgroup, N}));
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setComputePipelineState:p];
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&bp length:sizeof(bp) atIndex:1];
  impl_->bind_data(e, recs, nrecs * BREC * sizeof(uint32_t), 2);
  impl_->bind_data(e, d.data(), d.size() * sizeof(cfloat), 3);
  [e dispatchThreadgroups:MTLSizeMake(1ull << (n_ - B), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
  if (++impl_->pending >= FLUSH_EVERY) impl_->flush();
}

// --- reductions ----------------------------------------------------------------

std::vector<double> StateVector::probabilities(const reg_t &qubits) {
  ARPool arp_;
  check_qubits(n_, qubits, {});
  const uint32_t m = (uint32_t)qubits.size();
  Params prm = make_params(qubits, {});
  prm.cmask = 0;
  // Segments per output so that the grid has ~2^20 threads.
  uint32_t inner_bits = n_ - m;
  uint32_t logS = 0;
  if (m < 20) logS = std::min<uint32_t>(inner_bits, 20 - m);
  prm.logS = logS;
  prm.L = 1ull << (inner_bits - logS);
  const uint64_t nthreads = 1ull << (m + logS);
  id<MTLBuffer> out = [impl_->ctx.dev newBufferWithLength:nthreads * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
  auto p = impl_->ctx.pipeline("prob_partial");
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&prm length:sizeof(prm) atIndex:1];
  [e setBuffer:out offset:0 atIndex:2];
  impl_->dispatch(p, nthreads, impl_->default_tg(p));
  impl_->sync();
  const float *o = (const float *)out.contents;
  const uint64_t nout = 1ull << m, S = 1ull << logS;
  std::vector<double> res(nout, 0.0);
  for (uint64_t k = 0; k < nout; k++) {
    double acc = 0.0;
    for (uint64_t s = 0; s < S; s++) acc += o[(k << logS) | s];
    res[k] = acc;
  }
  return res;
}

double StateVector::norm() { return probabilities({})[0]; }

double StateVector::expval_pauli(uint64_t x_mask, uint64_t z_mask, uint32_t num_y) {
  ARPool arp_;
  const uint64_t N = size();
  if ((x_mask | z_mask) >> n_) throw std::invalid_argument("aer_metal: pauli mask out of range");
  Params prm;
  std::memset(&prm, 0, sizeof(prm));
  prm.cmask = x_mask;
  prm.qbit[0] = z_mask;
  const uint64_t nthreads = std::min<uint64_t>(N, 1ull << 20);
  prm.L = N / nthreads;
  id<MTLBuffer> out = [impl_->ctx.dev newBufferWithLength:nthreads * sizeof(float) * 2
                                                  options:MTLResourceStorageModeShared];
  auto p = impl_->ctx.pipeline("expval_partial");
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&prm length:sizeof(prm) atIndex:1];
  [e setBuffer:out offset:0 atIndex:2];
  impl_->dispatch(p, nthreads, impl_->default_tg(p));
  impl_->sync();
  const float *o = (const float *)out.contents;
  double re = 0.0, im = 0.0;
  for (uint64_t t = 0; t < nthreads; t++) {
    re += o[2 * t];
    im += o[2 * t + 1];
  }
  // multiply by i^num_y and take the real part
  switch (num_y & 3u) {
    case 0: return re;
    case 1: return -im;
    case 2: return -re;
    default: return im;
  }
}

std::vector<cdouble> StateVector::reduced_density_matrix(const reg_t &qubits) {
  ARPool arp_;
  check_qubits(n_, qubits, {});
  const uint32_t K = (uint32_t)qubits.size();
  if (K < 1 || K > 3) throw std::invalid_argument("aer_metal: reduced_density_matrix needs 1..3 qubits");
  Params prm = make_params(qubits, {});
  prm.cmask = 0;
  const uint64_t groups = 1ull << (n_ - K);
  const uint64_t nthreads = std::min<uint64_t>(groups, 1ull << 16);
  prm.L = groups / nthreads;
  const uint32_t D = 1u << K, NT = D * (D + 1) / 2;
  id<MTLBuffer> out = [impl_->ctx.dev newBufferWithLength:nthreads * NT * sizeof(float) * 2
                                                  options:MTLResourceStorageModeShared];
  auto p = impl_->ctx.pipeline("rdm_partial" + std::to_string(K));
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&prm length:sizeof(prm) atIndex:1];
  [e setBuffer:out offset:0 atIndex:2];
  impl_->dispatch(p, nthreads, std::min<uint32_t>(64, impl_->default_tg(p)));
  impl_->sync();
  const float *o = (const float *)out.contents;
  std::vector<double> re(NT, 0.0), im(NT, 0.0);
  for (uint64_t t = 0; t < nthreads; t++)
    for (uint32_t i = 0; i < NT; i++) {
      re[i] += o[2 * (t * NT + i)];
      im[i] += o[2 * (t * NT + i) + 1];
    }
  std::vector<cdouble> rho(D * D);
  uint32_t i = 0;
  for (uint32_t r = 0; r < D; r++)
    for (uint32_t c = r; c < D; c++, i++) {
      rho[r * D + c] = cdouble(re[i], im[i]);
      rho[c * D + r] = cdouble(re[i], -im[i]);
    }
  return rho;
}

std::vector<uint64_t> StateVector::sample_sorted(const std::vector<double> &rnds) {
  ARPool arp_;
  const uint64_t N = size();
  constexpr uint64_t C = 4096;  // SAMPLE_CHUNK in kernels.metal
  std::vector<uint64_t> res(rnds.size());
  if (rnds.empty()) return res;
  // Chunk probabilities on the GPU (one pass), so the host only scans chunks
  // that receive samples. Small states: plain host scan.
  std::vector<double> cs;
  uint64_t chunk = N;
  if (N >= (1ull << 16)) {
    chunk = C;
    const uint64_t nch = N / C;
    id<MTLBuffer> out = [impl_->ctx.dev newBufferWithLength:nch * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
    auto p = impl_->ctx.pipeline("chunk_sums");
    id<MTLComputeCommandEncoder> e = impl_->encoder();
    [e setComputePipelineState:p];
    [e setBuffer:impl_->buf offset:0 atIndex:0];
    [e setBuffer:out offset:0 atIndex:1];
    uint32_t tg = floor_pow2(std::min<uint64_t>(256, p.maxTotalThreadsPerThreadgroup));
    [e dispatchThreadgroups:MTLSizeMake(nch, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    impl_->sync();
    const float *o = (const float *)out.contents;
    cs.assign(o, o + nch);
  } else {
    impl_->sync();
    cs.assign(1, 2.0);  // one chunk; > any rnd so it is always scanned
  }
  const cfloat *d = (const cfloat *)impl_->buf.contents;
  double acc = 0.0;
  size_t r = 0;
  uint64_t last_nonzero = 0;
  for (uint64_t c = 0; c < cs.size() && r < rnds.size(); c++) {
    const double cp = cs[c];
    if (acc + cp <= rnds[r]) {
      acc += cp;
      if (cp > 0) last_nonzero = (c + 1) * chunk - 1;
      continue;
    }
    // scan this chunk in double
    const uint64_t i0 = c * chunk, i1 = std::min(N, i0 + chunk);
    double a2 = acc;
    uint64_t chunk_last = last_nonzero;
    for (uint64_t i = i0; i < i1 && r < rnds.size(); i++) {
      double pi = (double)std::norm(d[i]);
      a2 += pi;
      if (pi > 0) chunk_last = i;
      while (r < rnds.size() && rnds[r] < a2) res[r++] = i;
    }
    // float chunk sum slightly above the exact one: samples in the gap go to
    // the chunk's last non-zero amplitude
    if (chunk < N)
      while (r < rnds.size() && rnds[r] < acc + cp) res[r++] = chunk_last;
    last_nonzero = chunk_last;
    acc = (chunk < N) ? acc + cp : a2;
  }
  // float rounding: total may be slightly < 1; assign leftovers to the last
  // index with non-zero probability.
  while (r < rnds.size()) res[r++] = last_nonzero;
  return res;
}

// --- batched trajectories ------------------------------------------------------

namespace {
struct BPauliHost {
  uint64_t x, z;
  float ph[2];
  uint64_t pad;
};
static_assert(sizeof(BPauliHost) == 32, "BPauli layout");
}  // namespace

static uint64_t batch_count(uint32_t n, uint32_t nlow) {
  if (nlow == 0 || nlow > n) throw std::invalid_argument("aer_metal: bad nlow for batched op");
  return 1ull << (n - nlow);
}

void StateVector::copy_tiled(StateVector &src) {
  ARPool arp_;
  if (src.n_ > n_) throw std::invalid_argument("aer_metal: copy_tiled source is larger");
  if (&src == this) return;
  src.impl_->flush();
  uint64_t mask = (1ull << src.n_) - 1ull;
  auto p = impl_->ctx.pipeline("tile_copy");
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBuffer:src.impl_->buf offset:0 atIndex:1];
  [e setBytes:&mask length:sizeof(mask) atIndex:2];
  impl_->dispatch(p, size(), impl_->default_tg(p));
}

void StateVector::apply_batched_mat(const reg_t &qubits, uint32_t nlow, const cdouble *table,
                                    uint32_t ntab, const int32_t *idx, const double *scale) {
  ARPool arp_;
  const uint64_t B = batch_count(n_, nlow);
  check_qubits(nlow, qubits, {});
  const uint32_t K = (uint32_t)qubits.size();
  if (K < 1 || K > 4) throw std::invalid_argument("aer_metal: batched matrix needs 1..4 qubits");
  if (ntab == 0) return;
  const uint64_t D = 1ull << K;
  for (uint64_t s = 0; s < B; s++)
    if (idx[s] >= (int32_t)ntab) throw std::invalid_argument("aer_metal: batched matrix index");
  Params prm = make_params(qubits, {});
  prm.logS = nlow;
  std::vector<cfloat> m(ntab * D * D);
  for (uint64_t i = 0; i < m.size(); i++)
    m[i] = cfloat((float)table[i].real(), (float)table[i].imag());
  std::vector<float> sc(B);
  for (uint64_t s = 0; s < B; s++) sc[s] = (float)scale[s];
  auto p = impl_->ctx.pipeline("bmat" + std::to_string(K));
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&prm length:sizeof(prm) atIndex:1];
  impl_->bind_data(e, m.data(), m.size() * sizeof(cfloat), 2);
  impl_->bind_data(e, idx, B * sizeof(int32_t), 3);
  impl_->bind_data(e, sc.data(), B * sizeof(float), 4);
  impl_->dispatch(p, size() >> K, impl_->default_tg(p));
}

struct BProbHost {
  uint32_t logC, pad0;
  uint64_t qbit[4];
};
struct BSelHost {
  uint32_t G, M;
};

void StateVector::apply_batched_reset(const reg_t &qubits, uint32_t nlow, const double *u) {
  ARPool arp_;
  const uint64_t B = batch_count(n_, nlow);
  check_qubits(nlow, qubits, {});
  const uint32_t M = (uint32_t)qubits.size();
  if (M < 1 || M > 4) throw std::invalid_argument("aer_metal: batched reset needs 1..4 qubits");
  const uint64_t D = 1ull << M;
  // chunk of at most 2^14 amplitudes per threadgroup; depends on nlow only
  const uint32_t logC = std::min<uint32_t>(nlow, 14);
  const uint64_t G = 1ull << (nlow - logC);
  BProbHost bp;
  std::memset(&bp, 0, sizeof(bp));
  bp.logC = logC;
  for (uint32_t b = 0; b < M; b++) bp.qbit[b] = 1ull << qubits[b];
  BSelHost bs{(uint32_t)G, M};
  std::vector<float> uf(B);
  for (uint64_t s = 0; s < B; s++) uf[s] = u[s] < 0.0 ? -1.0f : (float)u[s];
  id<MTLDevice> dev = impl_->ctx.dev;
  id<MTLBuffer> part = [dev newBufferWithLength:B * G * D * sizeof(float)
                                        options:MTLResourceStorageModeShared];
  id<MTLBuffer> ib = [dev newBufferWithLength:B * sizeof(int32_t)
                                      options:MTLResourceStorageModeShared];
  id<MTLBuffer> sb = [dev newBufferWithLength:B * sizeof(float)
                                      options:MTLResourceStorageModeShared];
  // 1. per-chunk outcome histograms
  auto p1 = impl_->ctx.pipeline("bprob_partial" + std::to_string(M));
  uint32_t tg = (uint32_t)std::min<uint64_t>({256, (uint64_t)p1.maxTotalThreadsPerThreadgroup,
                                              1ull << logC});
  tg = floor_pow2(tg);
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setComputePipelineState:p1];
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&bp length:sizeof(bp) atIndex:1];
  [e setBuffer:part offset:0 atIndex:2];
  [e dispatchThreadgroups:MTLSizeMake(B * G, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
  if (++impl_->pending >= FLUSH_EVERY) impl_->flush();
  // 2. per-trajectory outcome + scale
  auto p2 = impl_->ctx.pipeline("bselect");
  e = impl_->encoder();
  [e setBuffer:part offset:0 atIndex:0];
  [e setBytes:&bs length:sizeof(bs) atIndex:1];
  impl_->bind_data(e, uf.data(), B * sizeof(float), 2);
  [e setBuffer:ib offset:0 atIndex:3];
  [e setBuffer:sb offset:0 atIndex:4];
  impl_->dispatch(p2, B, std::min<uint32_t>(64, impl_->default_tg(p2)));
  // 3. |0><o| / sqrt(p_o) per trajectory
  std::vector<cfloat> tab(D * D * D, cfloat(0.0f, 0.0f));
  for (uint64_t o = 0; o < D; o++) tab[o * D * D + o] = cfloat(1.0f, 0.0f);  // row 0, col o
  Params prm = make_params(qubits, {});
  prm.logS = nlow;
  auto p3 = impl_->ctx.pipeline("bmat" + std::to_string(M));
  e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&prm length:sizeof(prm) atIndex:1];
  impl_->bind_data(e, tab.data(), tab.size() * sizeof(cfloat), 2);
  [e setBuffer:ib offset:0 atIndex:3];
  [e setBuffer:sb offset:0 atIndex:4];
  impl_->dispatch(p3, size() >> M, impl_->default_tg(p3));
}

void StateVector::apply_batched_pauli(uint32_t nlow, const uint64_t *x, const uint64_t *z,
                                      const cdouble *ph) {
  ARPool arp_;
  const uint64_t B = batch_count(n_, nlow);
  const uint64_t lowmask = (1ull << nlow) - 1ull;
  std::vector<BPauliHost> q(B);
  for (uint64_t s = 0; s < B; s++) {
    if ((x[s] | z[s]) & ~lowmask) throw std::invalid_argument("aer_metal: batched pauli mask");
    q[s] = {x[s], z[s], {(float)ph[s].real(), (float)ph[s].imag()}, 0};
  }
  auto p = impl_->ctx.pipeline("bpauli");
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&nlow length:sizeof(nlow) atIndex:1];
  impl_->bind_data(e, q.data(), B * sizeof(BPauliHost), 2);
  impl_->dispatch(p, size(), impl_->default_tg(p));
}

void StateVector::apply_batched_project(uint32_t nlow, uint64_t qmask, const uint64_t *pat) {
  ARPool arp_;
  const uint64_t B = batch_count(n_, nlow);
  if (qmask >> nlow) throw std::invalid_argument("aer_metal: batched projection mask");
  auto p = impl_->ctx.pipeline("bproject");
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&nlow length:sizeof(nlow) atIndex:1];
  [e setBytes:&qmask length:sizeof(qmask) atIndex:2];
  impl_->bind_data(e, pat, B * sizeof(uint64_t), 3);
  impl_->dispatch(p, size(), impl_->default_tg(p));
}

std::vector<cdouble> StateVector::batched_rdm(const reg_t &qubits, uint32_t nlow) {
  ARPool arp_;
  const uint64_t B = batch_count(n_, nlow);
  check_qubits(nlow, qubits, {});
  const uint32_t K = (uint32_t)qubits.size();
  if (K < 1 || K > 3) throw std::invalid_argument("aer_metal: batched_rdm needs 1..3 qubits");
  Params prm = make_params(qubits, {});
  const uint64_t G = 1ull << (nlow - K);  // groups per trajectory
  uint64_t T = std::max<uint64_t>(1, (1ull << 16) / B);
  T = std::min<uint64_t>(T, G);
  uint32_t logT = 0;
  while ((1ull << (logT + 1)) <= T) logT++;
  T = 1ull << logT;
  prm.logS = logT;
  prm.L = G / T;
  const uint32_t D = 1u << K, NT = D * (D + 1) / 2;
  const uint64_t nthreads = B * T;
  id<MTLBuffer> out = [impl_->ctx.dev newBufferWithLength:nthreads * NT * sizeof(float) * 2
                                                  options:MTLResourceStorageModeShared];
  auto p = impl_->ctx.pipeline("brdm_partial" + std::to_string(K));
  id<MTLComputeCommandEncoder> e = impl_->encoder();
  [e setBuffer:impl_->buf offset:0 atIndex:0];
  [e setBytes:&prm length:sizeof(prm) atIndex:1];
  [e setBuffer:out offset:0 atIndex:2];
  impl_->dispatch(p, nthreads, std::min<uint32_t>(64, impl_->default_tg(p)));
  impl_->sync();
  const float *o = (const float *)out.contents;
  std::vector<cdouble> rho(B * D * D);
  std::vector<double> re(NT), im(NT);
  for (uint64_t s = 0; s < B; s++) {
    std::fill(re.begin(), re.end(), 0.0);
    std::fill(im.begin(), im.end(), 0.0);
    for (uint64_t t = s * T; t < (s + 1) * T; t++)
      for (uint32_t i = 0; i < NT; i++) {
        re[i] += o[2 * (t * NT + i)];
        im[i] += o[2 * (t * NT + i) + 1];
      }
    cdouble *r0 = rho.data() + s * D * D;
    uint32_t i = 0;
    for (uint32_t r = 0; r < D; r++)
      for (uint32_t c = r; c < D; c++, i++) {
        r0[r * D + c] = cdouble(re[i], im[i]);
        r0[c * D + r] = cdouble(re[i], -im[i]);
      }
  }
  return rho;
}

std::vector<uint64_t> StateVector::sample_batched(uint32_t nlow, const std::vector<double> &u) {
  ARPool arp_;
  const uint64_t B = batch_count(n_, nlow);
  if (u.size() != B) throw std::invalid_argument("aer_metal: sample_batched needs one u per trajectory");
  const uint64_t M = 1ull << nlow;  // amplitudes per trajectory
  constexpr uint64_t C = 4096;      // SAMPLE_CHUNK in kernels.metal
  std::vector<float> cs;
  if (M >= C) {  // GPU chunk sums, so the host scans one chunk per trajectory
    const uint64_t nch = size() / C;
    id<MTLBuffer> out = [impl_->ctx.dev newBufferWithLength:nch * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
    auto p = impl_->ctx.pipeline("chunk_sums");
    id<MTLComputeCommandEncoder> e = impl_->encoder();
    [e setComputePipelineState:p];
    [e setBuffer:impl_->buf offset:0 atIndex:0];
    [e setBuffer:out offset:0 atIndex:1];
    uint32_t tg = floor_pow2(std::min<uint64_t>(256, p.maxTotalThreadsPerThreadgroup));
    [e dispatchThreadgroups:MTLSizeMake(nch, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    impl_->sync();
    const float *o = (const float *)out.contents;
    cs.assign(o, o + nch);
  } else {
    impl_->sync();
  }
  const cfloat *d = (const cfloat *)impl_->buf.contents;
  const uint64_t chunk = M >= C ? C : M, cpt = M / chunk;  // chunks per trajectory
  std::vector<uint64_t> res(B);
  for (uint64_t s = 0; s < B; s++) {
    const cfloat *ds = d + s * M;
    double total = 0.0;
    if (M >= C) {
      for (uint64_t c = 0; c < cpt; c++) total += cs[s * cpt + c];
    } else {
      for (uint64_t i = 0; i < M; i++) total += (double)std::norm(ds[i]);
    }
    const double target = u[s] * total;
    double acc = 0.0;
    uint64_t found = M, last_nz = 0;
    for (uint64_t c = 0; c < cpt && found == M; c++) {
      const double cp = (M >= C) ? (double)cs[s * cpt + c] : total;
      if (M >= C && acc + cp <= target) {
        acc += cp;
        if (cp > 0) last_nz = (c + 1) * chunk - 1;
        continue;
      }
      for (uint64_t i = c * chunk; i < (c + 1) * chunk; i++) {
        double pi = (double)std::norm(ds[i]);
        if (pi > 0) last_nz = i;
        acc += pi;
        if (target < acc) {
          found = i;
          break;
        }
      }
    }
    // float rounding: leftovers go to the last amplitude with non-zero weight
    res[s] = found < M ? found : last_nz;
  }
  return res;
}

void StateVector::copy_from(StateVector &other) {
  ARPool arp_;
  if (other.n_ != n_) throw std::invalid_argument("aer_metal: copy_from size mismatch");
  if (&other == this) return;
  other.impl_->flush();
  impl_->flush();
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [impl_->ctx.queue commandBuffer];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromBuffer:other.impl_->buf sourceOffset:0 toBuffer:impl_->buf destinationOffset:0
                 size:sizeof(cfloat) * size()];
    [b endEncoding];
    [cb commit];
    impl_->last = cb;
  }
}

}  // namespace aer_metal
