// aer-metal: single-GPU complex64 statevector on Apple Metal.
// Host-side structure follows Qiskit Aer's QubitVectorThrust (Apache-2.0,
// (C) Copyright IBM 2018-2020); see NOTICE. Modified for Metal.
#pragma once
#include <complex>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace aer_metal {

using cfloat = std::complex<float>;
using cdouble = std::complex<double>;
using reg_t = std::vector<uint32_t>;

constexpr int MAX_SORTED = 40;
constexpr int MAX_TARGETS = 40;

// Must match `struct Params` in kernels.metal byte-for-byte.
struct Params {
  uint64_t cmask;
  uint32_t nsorted;
  uint32_t K;
  uint32_t logS;
  uint32_t pad;
  uint64_t L;
  uint32_t sorted[MAX_SORTED];
  uint64_t qbit[MAX_TARGETS];
};
static_assert(sizeof(Params) == 512, "Params layout");

constexpr int BREC = 32;          // uint32 words per block gate record
constexpr int BLOCK_MAX_BITS = 12; // 2^12 complex64 = 32 KiB threadgroup memory
struct BParams {
  uint32_t B;
  uint32_t ngates;
  uint32_t nsorted;
  uint32_t pad;
  uint32_t sorted[16];
  uint64_t off_lo[64];
  uint64_t off_hi[64];
};
static_assert(sizeof(BParams) == 1104, "BParams layout");

struct DeviceInfo {
  std::string name;
  uint64_t max_buffer_length;
  uint64_t recommended_working_set;
};
DeviceInfo device_info();
uint64_t allocated_bytes();  // MTLDevice.currentAllocatedSize

class StateVector {
public:
  explicit StateVector(uint32_t num_qubits);
  ~StateVector();
  StateVector(const StateVector &) = delete;
  StateVector &operator=(const StateVector &) = delete;

  uint32_t num_qubits() const { return n_; }
  uint64_t size() const { return 1ull << n_; }

  // state management
  void set_basis(uint64_t k);                       // |k>
  void set_state(const cfloat *data, uint64_t len); // full vector (complex64)
  void set_state(const cdouble *data, uint64_t len);
  void get_state(cfloat *out);                      // copies after sync
  const cfloat *data_ptr();                         // synced pointer (unified memory)

  // gates. Matrices are row-major D x D, qubits[0] = least significant bit.
  void apply_matrix(const reg_t &qubits, const cdouble *mat, const reg_t &controls = {});
  void apply_diagonal(const reg_t &qubits, const cdouble *diag);
  void apply_mcphase(const reg_t &qubits, cdouble phase);  // phase on |1..1>
  void apply_mcx(const reg_t &controls, uint32_t target);
  void apply_mcswap(const reg_t &controls, uint32_t q0, uint32_t q1);
  void apply_permutation(const reg_t &qubits,
                         const std::vector<std::pair<uint32_t, uint32_t>> &pairs);
  void initialize_component(const reg_t &qubits, const cdouble *state);
  // Blocked execution: apply a list of gate records (BREC uint32 words each,
  // layout in kernels.metal) to every block of 2^B amplitudes spanned by the
  // B ascending `local` qubits, in one pass. `data` holds the matrices.
  void apply_block(const reg_t &local, const uint32_t *recs, uint64_t nrecs,
                   const cdouble *data, uint64_t ndata);

  // reductions (finished on the host in double)
  std::vector<double> probabilities(const reg_t &qubits);
  double norm();
  // <psi| i^{ny} X^x Z^z |psi> real part (x_mask, z_mask over all qubits;
  // Y bits set in both masks and counted in num_y).
  double expval_pauli(uint64_t x_mask, uint64_t z_mask, uint32_t num_y);
  // Sample basis indices: rnds must be sorted ascending in [0, 1). Host scan
  // over unified memory in double precision (Aer's CPU sample_measure).
  std::vector<uint64_t> sample_sorted(const std::vector<double> &rnds);
  // GPU copy of another state of the same size.
  void copy_from(StateVector &other);

  void flush();        // commit pending work (non-blocking)
  void synchronize();  // flush + wait

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  uint32_t n_;
  uint32_t block_threads_ = 256;  // tuned at 26 q (256 < 512 < 1024 in GPU time)

public:
  void set_block_threads(uint32_t t) { block_threads_ = t ? t : 256; }  // tuning knob
};

}  // namespace aer_metal
