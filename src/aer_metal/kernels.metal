// aer-metal GPU kernels.
//
// This file is a port of kernel functors from Qiskit Aer
// (src/simulators/statevector/chunk/thrust_kernels.hpp), which is
//   (C) Copyright IBM 2018, 2019, 2020, licensed under the Apache License 2.0.
// Modified: rewritten as Metal Shading Language compute kernels operating on a
// complex64 (float2) statevector, since Apple GPUs have no FP64.
//
// Conventions (same as Aer/Qiskit): qubit q is bit q of the amplitude index
// (little-endian); for a K-qubit gate on qubits[0..K-1], qubits[0] is the least
// significant bit of the matrix row/column index.
//
// Every "group" kernel works like Aer's GateFuncBase::thread_to_index: thread g
// takes its index, inserts a 0 bit at every position in p.sorted (targets and
// controls, ascending), then ORs in p.cmask (the control bits) to get the base
// index of its group of 2^K amplitudes.

#include <metal_stdlib>
using namespace metal;

typedef float2 cplx;

#define MAX_SORTED 40
#define MAX_TARGETS 40

struct Params {
  ulong cmask;              // bits that must be 1 (controls), OR'd into base
  uint nsorted;             // entries in sorted[]
  uint K;                   // number of target qubits
  uint logS;                // probabilities: log2(#segments per output)
  uint pad;
  ulong L;                  // probabilities: inner iterations per thread
  uint sorted[MAX_SORTED];  // ascending bit positions to insert zeros at
  ulong qbit[MAX_TARGETS];  // 1 << qubits[b], in matrix (little-endian) order
};

inline cplx cmul(cplx a, cplx b) {
  return cplx(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

inline ulong grid_index(uint2 gid, uint2 gsz) {
  return ulong(gid.y) * ulong(gsz.x) + ulong(gid.x);
}

inline ulong insert_zeros(ulong i, constant Params &p) {
  for (uint k = 0; k < p.nsorted; k++) {
    uint q = p.sorted[k];
    ulong lo = i & ((1ul << q) - 1ul);
    i = ((i - lo) << 1) | lo;
  }
  return i;
}

inline ulong target_offset(ulong j, constant Params &p) {
  ulong off = 0;
  for (uint b = 0; b < p.K; b++)
    if ((j >> b) & 1ul) off |= p.qbit[b];
  return off;
}

// ---------------------------------------------------------------------------
// fill: |k> basis state
kernel void set_basis(device cplx *sv [[buffer(0)]],
                      constant ulong &k [[buffer(1)]],
                      uint2 gid [[thread_position_in_grid]],
                      uint2 gsz [[threads_per_grid]]) {
  ulong i = grid_index(gid, gsz);
  sv[i] = (i == k) ? cplx(1.0f, 0.0f) : cplx(0.0f, 0.0f);
}

// ---------------------------------------------------------------------------
// Dense K-qubit matrix (optionally controlled), amplitudes held in registers.
// Port of MatrixMult2x2 / 4x4 / 8x8 / 16x16 (+ MatrixMult2x2Controlled).
// M is row-major: out[r] = sum_c M[r*D + c] * in[c].
template <int K>
kernel void mat_reg(device cplx *sv [[buffer(0)]],
                    constant Params &p [[buffer(1)]],
                    constant cplx *M [[buffer(2)]],
                    uint2 gid [[thread_position_in_grid]],
                    uint2 gsz [[threads_per_grid]]) {
  constexpr int D = 1 << K;
  ulong base = insert_zeros(grid_index(gid, gsz), p) | p.cmask;
  cplx v[D];
  if (K < 5) {
    ulong idx[D];
    for (int j = 0; j < D; j++) {
      idx[j] = base + target_offset(j, p);
      v[j] = sv[idx[j]];
    }
    for (int r = 0; r < D; r++) {
      cplx acc = cplx(0.0f, 0.0f);
      for (int c = 0; c < D; c++) acc += cmul(M[r * D + c], v[c]);
      sv[idx[r]] = acc;
    }
  } else {
    // K = 5: holding 32 64-bit indices as well spills registers (measured
    // 290 GB/s vs 355 GB/s recomputing them).
    for (int j = 0; j < D; j++) v[j] = sv[base + target_offset(j, p)];
    for (int r = 0; r < D; r++) {
      cplx acc = cplx(0.0f, 0.0f);
      for (int c = 0; c < D; c++) acc += cmul(M[r * D + c], v[c]);
      sv[base + target_offset(r, p)] = acc;
    }
  }
}

template [[host_name("mat_reg1")]] kernel void mat_reg<1>(device cplx *, constant Params &, constant cplx *, uint2, uint2);
template [[host_name("mat_reg2")]] kernel void mat_reg<2>(device cplx *, constant Params &, constant cplx *, uint2, uint2);
template [[host_name("mat_reg3")]] kernel void mat_reg<3>(device cplx *, constant Params &, constant cplx *, uint2, uint2);
template [[host_name("mat_reg4")]] kernel void mat_reg<4>(device cplx *, constant Params &, constant cplx *, uint2, uint2);
template [[host_name("mat_reg5")]] kernel void mat_reg<5>(device cplx *, constant Params &, constant cplx *, uint2, uint2);

// ---------------------------------------------------------------------------
// Dense K-qubit matrix for larger K (<= 10) using threadgroup memory as the
// cache, one thread per amplitude. Port of MatrixMultNxN (GateFuncWithCache).
// M is COLUMN-major here (as in Aer): M[row + D*col], so neighbouring threads
// (rows) read neighbouring matrix entries.
kernel void mat_cached(device cplx *sv [[buffer(0)]],
                       constant Params &p [[buffer(1)]],
                       device const cplx *M [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]],
                       uint2 gsz [[threads_per_grid]],
                       uint lid [[thread_index_in_threadgroup]]) {
  threadgroup cplx cache[1024];
  const uint D = 1u << p.K;
  ulong t = grid_index(gid, gsz);
  uint row = uint(t) & (D - 1u);
  ulong base = insert_zeros(t >> p.K, p) | p.cmask;
  ulong idx = base + target_offset(row, p);
  cache[lid] = sv[idx];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint c0 = lid - row;
  cplx acc = cplx(0.0f, 0.0f);
  for (uint c = 0; c < D; c++) acc += cmul(M[row + D * c], cache[c0 + c]);
  sv[idx] = acc;
}

// ---------------------------------------------------------------------------
// Diagonal on K qubits (K <= 16); one thread per amplitude. Port of
// DiagonalMult2x2 / DiagonalMultNxN.
kernel void diag(device cplx *sv [[buffer(0)]],
                 constant Params &p [[buffer(1)]],
                 device const cplx *d [[buffer(2)]],
                 uint2 gid [[thread_position_in_grid]],
                 uint2 gsz [[threads_per_grid]]) {
  ulong i = grid_index(gid, gsz);
  uint im = 0;
  for (uint b = 0; b < p.K; b++)
    if (i & p.qbit[b]) im |= (1u << b);
  sv[i] = cmul(d[im], sv[i]);
}

// ---------------------------------------------------------------------------
// Multiply the single amplitude of each group where all sorted bits are 1 by
// a phase: mcphase / mcz / cz / cp / z / s / t ... (p.cmask = all bits).
// Port of DiagonalMult2x2Controlled restricted to its non-trivial element.
kernel void mcphase(device cplx *sv [[buffer(0)]],
                    constant Params &p [[buffer(1)]],
                    constant cplx &ph [[buffer(2)]],
                    uint2 gid [[thread_position_in_grid]],
                    uint2 gsz [[threads_per_grid]]) {
  ulong i = insert_zeros(grid_index(gid, gsz), p) | p.cmask;
  sv[i] = cmul(ph, sv[i]);
}

// ---------------------------------------------------------------------------
// Swap two amplitudes of each controlled group: mcx (o0 = 0, o1 = target bit)
// and mcswap (o0 = bit q0, o1 = bit q1). Port of CX_func / CSwap_func.
// qbit[0], qbit[1] hold the two offsets.
kernel void swap2(device cplx *sv [[buffer(0)]],
                  constant Params &p [[buffer(1)]],
                  uint2 gid [[thread_position_in_grid]],
                  uint2 gsz [[threads_per_grid]]) {
  ulong base = insert_zeros(grid_index(gid, gsz), p) | p.cmask;
  ulong i0 = base + p.qbit[0];
  ulong i1 = base + p.qbit[1];
  cplx a = sv[i0];
  sv[i0] = sv[i1];
  sv[i1] = a;
}

// ---------------------------------------------------------------------------
// Permutation of the 2^K amplitudes of each group: swap pairs (a, b).
// Port of Permutation. pairs[2*k], pairs[2*k+1]; count in p.L.
kernel void permute(device cplx *sv [[buffer(0)]],
                    constant Params &p [[buffer(1)]],
                    constant uint *pairs [[buffer(2)]],
                    uint2 gid [[thread_position_in_grid]],
                    uint2 gsz [[threads_per_grid]]) {
  ulong base = insert_zeros(grid_index(gid, gsz), p);
  for (ulong k = 0; k < p.L; k++) {
    ulong i0 = base + target_offset(pairs[2 * k], p);
    ulong i1 = base + target_offset(pairs[2 * k + 1], p);
    cplx a = sv[i0];
    sv[i0] = sv[i1];
    sv[i1] = a;
  }
}

// ---------------------------------------------------------------------------
// initialize_component: the K target qubits are assumed to be |0>; replace
// each group's |0..0> amplitude a by a * state[j] for every j.
// Port of initialize_component_func.
kernel void init_component(device cplx *sv [[buffer(0)]],
                           constant Params &p [[buffer(1)]],
                           device const cplx *st [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]],
                           uint2 gsz [[threads_per_grid]]) {
  ulong base = insert_zeros(grid_index(gid, gsz), p);
  cplx q0 = sv[base];
  uint D = 1u << p.K;
  for (uint j = 0; j < D; j++) sv[base + target_offset(j, p)] = cmul(q0, st[j]);
}

// ---------------------------------------------------------------------------
// Partial sums of probabilities. Thread t = (o << logS) | s handles output
// index o (bits placed at qubits qbit[0..K-1]) and segment s of the
// 2^(n-K) inner indices (inner index j = k*S + s, k < L; zeros inserted at the
// sorted measured positions). Port of probability_func / norm_func with the
// reduction split so the host can finish it in double precision.
kernel void prob_partial(device const cplx *sv [[buffer(0)]],
                         constant Params &p [[buffer(1)]],
                         device float *out [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]],
                         uint2 gsz [[threads_per_grid]]) {
  ulong t = grid_index(gid, gsz);
  ulong S = 1ul << p.logS;
  ulong s = t & (S - 1ul);
  ulong o = t >> p.logS;
  ulong obits = target_offset(o, p);
  float acc = 0.0f, comp = 0.0f;  // Kahan summation
  for (ulong k = 0; k < p.L; k++) {
    ulong i = insert_zeros(k * S + s, p) | obits;
    cplx a = sv[i];
    float y = (a.x * a.x + a.y * a.y) - comp;
    float tt = acc + y;
    comp = (tt - acc) - y;
    acc = tt;
  }
  out[t] = acc;
}

// ---------------------------------------------------------------------------
// Pauli expectation value partial sums. Port of expval_pauli_func:
//   sum_i conj(sv[i ^ x]) * (-1)^popcount(i & z) * sv[i]
// (the host multiplies by i^{#Y} and takes the real part). Thread t sums
// indices i = k * T + t, k < p.L, T = threads in grid; result is complex.
// x mask in p.cmask, z mask in p.qbit[0].
kernel void expval_partial(device const cplx *sv [[buffer(0)]],
                           constant Params &p [[buffer(1)]],
                           device float2 *out [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]],
                           uint2 gsz [[threads_per_grid]]) {
  ulong t = grid_index(gid, gsz);
  ulong T = ulong(gsz.x) * ulong(gsz.y);
  ulong xm = p.cmask, zm = p.qbit[0];
  float2 acc = float2(0.0f), comp = float2(0.0f);
  for (ulong k = 0; k < p.L; k++) {
    ulong i = k * T + t;
    cplx a = sv[i];
    cplx b = sv[i ^ xm];
    // conj(b) * a
    float2 v = float2(b.x * a.x + b.y * a.y, b.x * a.y - b.y * a.x);
    if (popcount(i & zm) & 1u) v = -v;
    float2 y = v - comp;
    float2 tt = acc + y;
    comp = (tt - acc) - y;
    acc = tt;
  }
  out[t] = acc;
}

// ---------------------------------------------------------------------------
// Reduced density matrix of K <= 3 target qubits, partial sums:
//   rho[r][c] = sum_groups psi[base + off(r)] * conj(psi[base + off(c)])
// Thread t sums groups g = k * T + t, k < p.L (T threads); it writes the upper
// triangle (r <= c, row-major order) of its partial matrix, D(D+1)/2 complex
// values. The host adds the partials in double. Used for Kraus-operator
// probabilities: p_j = Tr(K_j^dag K_j rho) (all j from one pass; Aer computes
// each norm ||K_j psi||^2 with a separate norm_func pass).
template <int K>
kernel void rdm_partial(device const cplx *sv [[buffer(0)]],
                        constant Params &p [[buffer(1)]],
                        device float2 *out [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]],
                        uint2 gsz [[threads_per_grid]]) {
  constexpr int D = 1 << K;
  constexpr int NT = D * (D + 1) / 2;
  ulong t = grid_index(gid, gsz);
  ulong T = ulong(gsz.x) * ulong(gsz.y);
  float2 acc[NT];
  for (int i = 0; i < NT; i++) acc[i] = float2(0.0f);
  for (ulong k = 0; k < p.L; k++) {
    ulong base = insert_zeros(k * T + t, p);
    cplx v[D];
    for (int j = 0; j < D; j++) v[j] = sv[base + target_offset(j, p)];
    int e = 0;
    for (int r = 0; r < D; r++)
      for (int c = r; c < D; c++, e++)
        // v[r] * conj(v[c])
        acc[e] += float2(v[r].x * v[c].x + v[r].y * v[c].y, v[r].y * v[c].x - v[r].x * v[c].y);
  }
  for (int i = 0; i < NT; i++) out[t * NT + i] = acc[i];
}

template [[host_name("rdm_partial1")]] kernel void rdm_partial<1>(device const cplx *, constant Params &, device float2 *, uint2, uint2);
template [[host_name("rdm_partial2")]] kernel void rdm_partial<2>(device const cplx *, constant Params &, device float2 *, uint2, uint2);
template [[host_name("rdm_partial3")]] kernel void rdm_partial<3>(device const cplx *, constant Params &, device float2 *, uint2, uint2);

// ---------------------------------------------------------------------------
// Blocked execution (cache blocking, after Aer's chunk-local "blocking
// qubits" idea, done in threadgroup memory). Each threadgroup loads the
// 2^B amplitudes whose non-local bits equal its block index, applies a list
// of gates whose targets are all among the B local qubits (controls and
// diagonal bits may be anywhere: non-local bits are constant within a block),
// then writes the block back: one pass over memory for the whole list.
//
// Local index bit b <-> global qubit local[b] (ascending), so off_lo/off_hi
// map a local index to its global offset. Gate records are BREC uint32 words:
//   0 type (0 mat, 1 diag, 2 mcphase, 3 swap pair)   1 k (#targets / #diag bits)
//   2 nins   3 lor (local bits forced to 1)   4,5 non-local mask (lo, hi)
//   6 data offset   7 swap: o0 | o1 << 16
//   8..15 pos[8]: mat targets (local bit, matrix order); diag bits: local bit,
//         or 0x100 | global qubit for a non-local bit
//   16..31 ins[16]: ascending local bits where zeros are inserted
// Type 4 (phase sum) has k terms in the following ceil(k/8) records, 4 words
// each: local mask, non-local mask lo, hi, angle (float32 bits).
// (Keeping records in device memory and reading fields on use measured
// faster than copying them into registers or using the constant space.)
#define BREC 32
#define BLOCK_MAX 4096
#define PS_AMPS 16  // phase sum: amplitudes per thread held in registers (4096 / 256)

struct BParams {
  uint B;
  uint ngates;
  uint nsorted;
  uint pad;
  uint sorted[16];
  ulong off_lo[64];
  ulong off_hi[64];
};

inline uint ins_local(uint i, device const uint *r) {
  uint n = r[2];
  for (uint k = 0; k < n; k++) {
    uint q = r[16 + k];
    uint lo = i & ((1u << q) - 1u);
    i = ((i - lo) << 1) | lo;
  }
  return i;
}

template <int K>
inline void block_mat(threadgroup cplx *s, device const uint *r, device const cplx *M,
                      uint ngroups, uint lid, uint tgs) {
  constexpr int D = 1 << K;
  uint off[D];
  for (int j = 0; j < D; j++) {
    uint o = 0;
    for (int b = 0; b < K; b++)
      if ((j >> b) & 1) o |= 1u << r[8 + b];
    off[j] = o;
  }
  uint lor = r[3];
  for (uint t = lid; t < ngroups; t += tgs) {
    uint j0 = ins_local(t, r) | lor;
    cplx v[D];
    for (int j = 0; j < D; j++) v[j] = s[j0 + off[j]];
    for (int row = 0; row < D; row++) {
      cplx acc = cplx(0.0f, 0.0f);
      for (int c = 0; c < D; c++) acc += cmul(M[row * D + c], v[c]);
      s[j0 + off[row]] = acc;
    }
  }
}

template <int NL>
inline void block_diag(threadgroup cplx *s, device const cplx *M, uint nl,
                       thread const uint *lpos, thread const uint *lbit, uint N, uint lid,
                       uint tgs) {
  uint p[NL > 0 ? NL : 1], q[NL > 0 ? NL : 1];
  for (int b = 0; b < NL; b++) {
    p[b] = lpos[b];
    q[b] = lbit[b];
  }
  for (uint j = lid; j < N; j += tgs) {
    uint im = nl;
    for (int b = 0; b < NL; b++) im |= ((j >> p[b]) & 1u) << q[b];
    s[j] = cmul(M[im], s[j]);
  }
}

kernel void block_apply(device cplx *sv [[buffer(0)]],
                        constant BParams &bp [[buffer(1)]],
                        device const uint *G [[buffer(2)]],
                        device const cplx *data [[buffer(3)]],
                        uint tgid [[threadgroup_position_in_grid]],
                        uint lid [[thread_position_in_threadgroup]],
                        uint tgs [[threads_per_threadgroup]]) {
  threadgroup cplx s[BLOCK_MAX];
  ulong base = tgid;
  for (uint k = 0; k < bp.nsorted; k++) {
    uint q = bp.sorted[k];
    ulong lo = base & ((1ul << q) - 1ul);
    base = ((base - lo) << 1) | lo;
  }
  const uint N = 1u << bp.B;
  for (uint j = lid; j < N; j += tgs) s[j] = sv[base | bp.off_lo[j & 63u] | bp.off_hi[j >> 6]];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint g = 0; g < bp.ngates; g++) {
    device const uint *r = G + BREC * g;
    ulong nlm = ulong(r[4]) | (ulong(r[5]) << 32);
    if ((base & nlm) == nlm) {  // uniform across the threadgroup
      uint type = r[0], k = r[1];
      uint ngroups = N >> r[2];
      device const cplx *M = data + r[6];
      if (type == 0) {
        switch (k) {
          case 1: block_mat<1>(s, r, M, ngroups, lid, tgs); break;
          case 2: block_mat<2>(s, r, M, ngroups, lid, tgs); break;
          case 3: block_mat<3>(s, r, M, ngroups, lid, tgs); break;
          case 4: block_mat<4>(s, r, M, ngroups, lid, tgs); break;
          default: block_mat<5>(s, r, M, ngroups, lid, tgs); break;
        }
      } else if (type == 1) {
        // non-local bits are constant in the block; local ones go to registers
        uint nl = 0, nloc = 0, lpos[8], lbit[8];
        for (uint b = 0; b < k; b++) {
          uint c = r[8 + b];
          if (c & 0x100u) {
            nl |= uint((base >> (c & 0xffu)) & 1ul) << b;
          } else {
            lpos[nloc] = c;
            lbit[nloc] = b;
            nloc++;
          }
        }
        switch (nloc) {  // unrolled: dynamic indexing would put lpos/lbit on the stack
          case 0: block_diag<0>(s, M, nl, lpos, lbit, N, lid, tgs); break;
          case 1: block_diag<1>(s, M, nl, lpos, lbit, N, lid, tgs); break;
          case 2: block_diag<2>(s, M, nl, lpos, lbit, N, lid, tgs); break;
          case 3: block_diag<3>(s, M, nl, lpos, lbit, N, lid, tgs); break;
          case 4: block_diag<4>(s, M, nl, lpos, lbit, N, lid, tgs); break;
          default:
            for (uint j = lid; j < N; j += tgs) {
              uint im = nl;
              for (uint b = 0; b < nloc; b++) im |= ((j >> lpos[b]) & 1u) << lbit[b];
              s[j] = cmul(M[im], s[j]);
            }
        }
      } else if (type == 4) {
        // phase sum: amplitude j gets exp(i * sum of theta_t over terms whose
        // local mask is set in j and non-local mask is set in the block base)
        device const uint *tm = r + BREC;
        if (N <= PS_AMPS * tgs) {
          // terms outer (each read once per thread), this thread's amplitudes inner
          float th[PS_AMPS];
          for (uint a = 0; a < PS_AMPS; a++) th[a] = 0.0f;
          for (uint t = 0; t < k; t++) {
            device const uint *e = tm + 4 * t;
            ulong nm = ulong(e[1]) | (ulong(e[2]) << 32);
            if ((base & nm) != nm) continue;  // uniform
            uint lm = e[0];
            float v = as_type<float>(e[3]);
            for (uint a = 0; a < PS_AMPS; a++) {
              uint j = lid + a * tgs;
              th[a] += ((j & lm) == lm) ? v : 0.0f;
            }
          }
          for (uint a = 0; a < PS_AMPS; a++) {
            uint j = lid + a * tgs;
            if (j < N) {
              float c, sn = sincos(th[a], c);
              s[j] = cmul(cplx(c, sn), s[j]);
            }
          }
        } else {
          for (uint j = lid; j < N; j += tgs) {
            float th = 0.0f;
            for (uint t = 0; t < k; t++) {
              device const uint *e = tm + 4 * t;
              ulong nm = ulong(e[1]) | (ulong(e[2]) << 32);
              if ((base & nm) == nm && (j & e[0]) == e[0]) th += as_type<float>(e[3]);
            }
            float c, sn = sincos(th, c);
            s[j] = cmul(cplx(c, sn), s[j]);
          }
        }
      } else if (type == 2) {
        cplx ph = M[0];
        uint lor = r[3];
        for (uint t = lid; t < ngroups; t += tgs) {
          uint j = ins_local(t, r) | lor;
          s[j] = cmul(ph, s[j]);
        }
      } else {
        uint lor = r[3], o0 = r[7] & 0xffffu, o1 = r[7] >> 16;
        for (uint t = lid; t < ngroups; t += tgs) {
          uint j = ins_local(t, r) | lor;
          cplx a = s[j + o0];
          s[j + o0] = s[j + o1];
          s[j + o1] = a;
        }
      }
    }
    if (r[0] == 4) g += (r[1] + 7u) / 8u;  // skip the term continuation records
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint j = lid; j < N; j += tgs) sv[base | bp.off_lo[j & 63u] | bp.off_hi[j >> 6]] = s[j];
}

// ---------------------------------------------------------------------------
// Probability of each contiguous chunk of SAMPLE_CHUNK amplitudes (one
// threadgroup per chunk). The host walks these sums in double precision and
// scans only the chunks that receive samples (sample_measure).
#define SAMPLE_CHUNK 4096
kernel void chunk_sums(device const cplx *sv [[buffer(0)]],
                       device float *out [[buffer(1)]],
                       uint tgid [[threadgroup_position_in_grid]],
                       uint lid [[thread_position_in_threadgroup]],
                       uint tgs [[threads_per_threadgroup]],
                       uint sid [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  ulong base = ulong(tgid) * SAMPLE_CHUNK;
  float acc = 0.0f;
  for (uint j = lid; j < SAMPLE_CHUNK; j += tgs) {
    cplx a = sv[base + j];
    acc += a.x * a.x + a.y * a.y;
  }
  acc = simd_sum(acc);
  if (lane == 0) part[sid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    float t = 0.0f;
    for (uint i = 0; i < (tgs + 31u) / 32u; i++) t += part[i];
    out[tgid] = t;
  }
}

// ---------------------------------------------------------------------------
// Batched trajectories (port of Aer's BatchShotsExecutor kernels,
// batched_pauli_func / batched Kraus / batched measure in
// src/simulators/statevector/chunk/thrust_kernels.hpp, modified): B = 2^b
// trajectories of an nlow-qubit circuit live in one (nlow + b)-qubit vector;
// trajectory s = index >> nlow. Per-trajectory parameters come from buffers.

// dst[i] = src[i & mask]: every trajectory starts from the same state.
kernel void tile_copy(device cplx *dst [[buffer(0)]],
                      device const cplx *src [[buffer(1)]],
                      constant ulong &mask [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]],
                      uint2 gsz [[threads_per_grid]]) {
  ulong i = grid_index(gid, gsz);
  dst[i] = src[i & mask];
}

// Per-trajectory dense K-qubit matrix: trajectory s applies scale[s] *
// tab[idx[s]] (row-major D x D), or nothing when idx[s] < 0. p.logS = nlow.
template <int K>
kernel void bmat(device cplx *sv [[buffer(0)]],
                 constant Params &p [[buffer(1)]],
                 device const cplx *tab [[buffer(2)]],
                 device const int *idx [[buffer(3)]],
                 device const float *scale [[buffer(4)]],
                 uint2 gid [[thread_position_in_grid]],
                 uint2 gsz [[threads_per_grid]]) {
  constexpr int D = 1 << K;
  ulong base = insert_zeros(grid_index(gid, gsz), p) | p.cmask;
  ulong s = base >> p.logS;
  int j = idx[s];
  if (j < 0) return;
  device const cplx *M = tab + ulong(j) * D * D;
  float sc = scale[s];
  cplx v[D];
  ulong ix[D];
  for (int c = 0; c < D; c++) {
    ix[c] = base + target_offset(c, p);
    v[c] = sv[ix[c]];
  }
  for (int r = 0; r < D; r++) {
    cplx acc = cplx(0.0f, 0.0f);
    for (int c = 0; c < D; c++) acc += cmul(M[r * D + c], v[c]);
    sv[ix[r]] = acc * sc;
  }
}

template [[host_name("bmat1")]] kernel void bmat<1>(device cplx *, constant Params &, device const cplx *, device const int *, device const float *, uint2, uint2);
template [[host_name("bmat2")]] kernel void bmat<2>(device cplx *, constant Params &, device const cplx *, device const int *, device const float *, uint2, uint2);
template [[host_name("bmat3")]] kernel void bmat<3>(device cplx *, constant Params &, device const cplx *, device const int *, device const float *, uint2, uint2);
template [[host_name("bmat4")]] kernel void bmat<4>(device cplx *, constant Params &, device const cplx *, device const int *, device const float *, uint2, uint2);

// Per-trajectory Pauli X^x Z^z times a complex factor ph (port of
// batched_pauli_func): psi'[i ^ x] = ph * (-1)^popcount(i & z) * psi[i].
// One thread per amplitude; with x != 0 the thread whose top x bit is 0 swaps
// the pair. x = z = 0 just scales the trajectory by ph.
struct BPauli {
  ulong x;
  ulong z;
  float2 ph;
  ulong pad;
};

kernel void bpauli(device cplx *sv [[buffer(0)]],
                   constant uint &nlow [[buffer(1)]],
                   device const BPauli *prm [[buffer(2)]],
                   uint2 gid [[thread_position_in_grid]],
                   uint2 gsz [[threads_per_grid]]) {
  ulong i = grid_index(gid, gsz);
  BPauli q = prm[i >> nlow];
  if (q.x == 0 && q.z == 0 && q.ph.x == 1.0f && q.ph.y == 0.0f) return;  // identity
  if (q.x == 0) {
    cplx a = cmul(q.ph, sv[i]);
    sv[i] = (popcount(i & q.z) & 1u) ? -a : a;
    return;
  }
  uint h = 63u - clz(q.x);
  if ((i >> h) & 1ul) return;
  ulong j = i ^ q.x;
  cplx a0 = cmul(q.ph, sv[i]);
  cplx a1 = cmul(q.ph, sv[j]);
  sv[j] = (popcount(i & q.z) & 1u) ? -a0 : a0;
  sv[i] = (popcount(j & q.z) & 1u) ? -a1 : a1;
}

// Per-trajectory projection: keep amplitudes whose `qmask` bits equal pat[s];
// pat[s] with bit 63 set leaves trajectory s unchanged.
kernel void bproject(device cplx *sv [[buffer(0)]],
                     constant uint &nlow [[buffer(1)]],
                     constant ulong &qmask [[buffer(2)]],
                     device const ulong *pat [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]],
                     uint2 gsz [[threads_per_grid]]) {
  ulong i = grid_index(gid, gsz);
  ulong pt = pat[i >> nlow];
  if ((pt >> 63) == 0ul && (i & qmask) != pt) sv[i] = cplx(0.0f, 0.0f);
}

// Per-trajectory reduced density matrix partial sums (K <= 3): thread t
// serves trajectory s = t >> logS and sums its groups k * T + (t & (T-1)),
// k < L (T = 2^logS threads per trajectory, G = L * T groups per trajectory).
// Output: upper triangle per thread like rdm_partial.
template <int K>
kernel void brdm_partial(device const cplx *sv [[buffer(0)]],
                         constant Params &p [[buffer(1)]],
                         device float2 *out [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]],
                         uint2 gsz [[threads_per_grid]]) {
  constexpr int D = 1 << K;
  constexpr int NT = D * (D + 1) / 2;
  ulong t = grid_index(gid, gsz);
  ulong T = 1ul << p.logS;
  ulong s = t >> p.logS, tt = t & (T - 1ul);
  ulong g0 = s * (p.L * T) + tt;
  float2 acc[NT];
  for (int i = 0; i < NT; i++) acc[i] = float2(0.0f);
  for (ulong k = 0; k < p.L; k++) {
    ulong base = insert_zeros(g0 + k * T, p);
    cplx v[D];
    for (int j = 0; j < D; j++) v[j] = sv[base + target_offset(j, p)];
    int e = 0;
    for (int r = 0; r < D; r++)
      for (int c = r; c < D; c++, e++)
        acc[e] += float2(v[r].x * v[c].x + v[r].y * v[c].y, v[r].y * v[c].x - v[r].x * v[c].y);
  }
  for (int i = 0; i < NT; i++) out[t * NT + i] = acc[i];
}

template [[host_name("brdm_partial1")]] kernel void brdm_partial<1>(device const cplx *, constant Params &, device float2 *, uint2, uint2);
template [[host_name("brdm_partial2")]] kernel void brdm_partial<2>(device const cplx *, constant Params &, device float2 *, uint2, uint2);
template [[host_name("brdm_partial3")]] kernel void brdm_partial<3>(device const cplx *, constant Params &, device float2 *, uint2, uint2);

// ---------------------------------------------------------------------------
// Batched reset without a host round trip (two passes, then bmat reads the
// device-side idx / scale written by bselect).
//
// bprob_partial<M>: threadgroup t = s * G + g sums |psi|^2 over the 2^logC
// amplitudes [t * 2^logC, (t + 1) * 2^logC) of trajectory s (G = 2^(nlow - logC)
// chunks per trajectory), binned by the M outcome bits qbit[0..M-1]; writes
// out[t * D + o]. The summation order depends only on nlow, never on the batch
// size, so B = 1 and B = 1024 draw identical outcomes for the same uniforms.
struct BProb {
  uint logC;
  uint pad0;
  ulong qbit[4];
};

#define BPROB_TG 256

template <int M>
kernel void bprob_partial(device const cplx *sv [[buffer(0)]],
                          constant BProb &p [[buffer(1)]],
                          device float *out [[buffer(2)]],
                          uint t [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint ntg [[threads_per_threadgroup]]) {
  constexpr int D = 1 << M;
  threadgroup float sh[BPROB_TG * D];
  float acc[D];
  for (int o = 0; o < D; o++) acc[o] = 0.0f;
  const ulong C = 1ul << p.logC;
  const ulong base = ulong(t) << p.logC;
  for (ulong k = tid; k < C; k += ntg) {
    ulong i = base + k;
    cplx a = sv[i];
    float w = a.x * a.x + a.y * a.y;
    uint o = 0;
    for (int b = 0; b < M; b++)
      if (i & p.qbit[b]) o |= 1u << b;
    for (int c = 0; c < D; c++) acc[c] += (uint(c) == o) ? w : 0.0f;  // no dynamic register index
  }
  for (int o = 0; o < D; o++) sh[tid * D + o] = acc[o];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = ntg >> 1; st > 0; st >>= 1) {
    if (tid < st)
      for (int o = 0; o < D; o++) sh[tid * D + o] += sh[(tid + st) * D + o];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid < uint(D)) out[ulong(t) * D + tid] = sh[tid];
}

template [[host_name("bprob_partial1")]] kernel void bprob_partial<1>(device const cplx *, constant BProb &, device float *, uint, uint, uint);
template [[host_name("bprob_partial2")]] kernel void bprob_partial<2>(device const cplx *, constant BProb &, device float *, uint, uint, uint);
template [[host_name("bprob_partial3")]] kernel void bprob_partial<3>(device const cplx *, constant BProb &, device float *, uint, uint, uint);
template [[host_name("bprob_partial4")]] kernel void bprob_partial<4>(device const cplx *, constant BProb &, device float *, uint, uint, uint);

// bselect: one thread per trajectory s. Sums its G partial histograms, draws
// the outcome o by inverse CDF at u[s] (Aer's measure_probs sampling: first o
// with u * total < cum[o]), and writes idx[s] = o, scale[s] = 1 / sqrt(p_o).
// u[s] < 0 marks an inactive trajectory (idx = -1: bmat leaves it unchanged).
struct BSel {
  uint G;
  uint M;
};

kernel void bselect(device const float *part [[buffer(0)]],
                    constant BSel &p [[buffer(1)]],
                    device const float *u [[buffer(2)]],
                    device int *idx [[buffer(3)]],
                    device float *scale [[buffer(4)]],
                    uint s [[thread_position_in_grid]]) {
  const float us = u[s];
  if (us < 0.0f) {
    idx[s] = -1;
    scale[s] = 1.0f;
    return;
  }
  const uint D = 1u << p.M;
  float pr[16];
  for (uint o = 0; o < 16; o++) pr[o] = 0.0f;
  for (uint g = 0; g < p.G; g++)
    for (uint o = 0; o < D; o++) pr[o] += part[(ulong(s) * p.G + g) * D + o];
  float tot = 0.0f;
  for (uint o = 0; o < D; o++) tot += pr[o];
  const float target = us * tot;
  float cum = 0.0f;
  uint sel = D - 1;
  for (uint o = 0; o < D; o++) {
    cum += pr[o];
    if (target < cum) {
      sel = o;
      break;
    }
  }
  idx[s] = int(sel);
  scale[s] = rsqrt(max(pr[sel], 1e-30f));
}
