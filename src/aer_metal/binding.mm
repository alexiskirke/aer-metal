// nanobind binding for aer_metal._core
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "metal_state.h"

namespace nb = nanobind;
using namespace aer_metal;

using CArr1 = nb::ndarray<const cdouble, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using CArr2 = nb::ndarray<const cdouble, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using FArr1 = nb::ndarray<const cfloat, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

static void check_square(const CArr2 &m, size_t nq) {
  size_t D = size_t(1) << nq;
  if (m.shape(0) != D || m.shape(1) != D)
    throw std::invalid_argument("matrix shape does not match number of qubits");
}

NB_MODULE(_core, m) {
  m.doc() = "aer-metal core: complex64 statevector on Apple Metal";

  m.def("device_info", []() {
    DeviceInfo d = device_info();
    nb::dict r;
    r["name"] = d.name;
    r["max_buffer_length"] = d.max_buffer_length;
    r["recommended_max_working_set_size"] = d.recommended_working_set;
    return r;
  });

  m.def("allocated_bytes", &allocated_bytes,
        "bytes currently allocated on the Metal device (all buffers)");

  nb::class_<StateVector>(m, "StateVector")
      .def(nb::init<uint32_t>(), nb::arg("num_qubits"))
      .def_prop_ro("num_qubits", &StateVector::num_qubits)
      .def_prop_ro("size", &StateVector::size)
      .def("set_basis", &StateVector::set_basis, nb::arg("k"))
      .def("set_state_c64", [](StateVector &s, FArr1 a) { s.set_state(a.data(), a.shape(0)); })
      .def("set_state_c128", [](StateVector &s, CArr1 a) { s.set_state(a.data(), a.shape(0)); })
      .def("get_state",
           [](StateVector &s) {
             uint64_t n = s.size();
             cfloat *buf = new cfloat[n];
             s.get_state(buf);
             nb::capsule owner(buf, [](void *p) noexcept { delete[] (cfloat *)p; });
             return nb::ndarray<nb::numpy, cfloat, nb::ndim<1>>(buf, {(size_t)n}, owner);
           })
      .def("apply_matrix",
           [](StateVector &s, const reg_t &q, CArr2 mat, const reg_t &controls) {
             check_square(mat, q.size());
             s.apply_matrix(q, mat.data(), controls);
           },
           nb::arg("qubits"), nb::arg("matrix"), nb::arg("controls") = reg_t{})
      .def("apply_diagonal",
           [](StateVector &s, const reg_t &q, CArr1 d) {
             if (d.shape(0) != (size_t(1) << q.size()))
               throw std::invalid_argument("diagonal length does not match number of qubits");
             s.apply_diagonal(q, d.data());
           },
           nb::arg("qubits"), nb::arg("diag"))
      .def("apply_mcphase", &StateVector::apply_mcphase, nb::arg("qubits"), nb::arg("phase"))
      .def("apply_mcx", &StateVector::apply_mcx, nb::arg("controls"), nb::arg("target"))
      .def("apply_mcswap", &StateVector::apply_mcswap, nb::arg("controls"), nb::arg("q0"),
           nb::arg("q1"))
      .def("apply_permutation", &StateVector::apply_permutation, nb::arg("qubits"),
           nb::arg("pairs"))
      .def("initialize_component",
           [](StateVector &s, const reg_t &q, CArr1 st) {
             if (st.shape(0) != (size_t(1) << q.size()))
               throw std::invalid_argument("state length does not match number of qubits");
             s.initialize_component(q, st.data());
           },
           nb::arg("qubits"), nb::arg("state"))
      .def("apply_block",
           [](StateVector &s, const reg_t &local,
              nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> recs, CArr1 data) {
             if (recs.size() % BREC != 0)
               throw std::invalid_argument("block records: size must be a multiple of 32");
             s.apply_block(local, recs.data(), recs.size() / BREC, data.data(), data.shape(0));
           },
           nb::arg("local"), nb::arg("records"), nb::arg("data"))
      .def("set_block_threads", &StateVector::set_block_threads, nb::arg("threads"))
      .def("probabilities",
           [](StateVector &s, const reg_t &q) {
             std::vector<double> r = s.probabilities(q);
             double *buf = new double[r.size()];
             std::copy(r.begin(), r.end(), buf);
             nb::capsule owner(buf, [](void *p) noexcept { delete[] (double *)p; });
             return nb::ndarray<nb::numpy, double, nb::ndim<1>>(buf, {r.size()}, owner);
           },
           nb::arg("qubits"))
      .def("reduced_density_matrix",
           [](StateVector &s, const reg_t &q) {
             std::vector<cdouble> r = s.reduced_density_matrix(q);
             size_t D = size_t(1) << q.size();
             cdouble *buf = new cdouble[r.size()];
             std::copy(r.begin(), r.end(), buf);
             nb::capsule owner(buf, [](void *p) noexcept { delete[] (cdouble *)p; });
             return nb::ndarray<nb::numpy, cdouble, nb::ndim<2>>(buf, {D, D}, owner);
           },
           nb::arg("qubits"))
      .def("norm", &StateVector::norm)
      .def("expval_pauli", &StateVector::expval_pauli, nb::arg("x_mask"), nb::arg("z_mask"),
           nb::arg("num_y"))
      .def("sample_sorted", &StateVector::sample_sorted, nb::arg("rnds"))
      .def("copy_from", &StateVector::copy_from, nb::arg("other"))
      .def("state_view",
           [](StateVector &s) {
             // zero-copy view of the unified-memory buffer (valid until the next GPU op)
             const cfloat *p = s.data_ptr();
             return nb::ndarray<nb::numpy, const cfloat, nb::ndim<1>>(p, {(size_t)s.size()},
                                                                       nb::handle());
           },
           nb::rv_policy::reference_internal)
      .def("copy_tiled", &StateVector::copy_tiled, nb::arg("src"))
      .def("apply_batched_mat",
           [](StateVector &s, const reg_t &q, uint32_t nlow,
              nb::ndarray<const cdouble, nb::ndim<3>, nb::c_contig, nb::device::cpu> tab,
              nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> idx,
              nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> scale) {
             size_t D = size_t(1) << q.size();
             if (tab.shape(1) != D || tab.shape(2) != D)
               throw std::invalid_argument("matrix table shape does not match number of qubits");
             uint64_t B = s.size() >> nlow;
             if (idx.shape(0) != B || scale.shape(0) != B)
               throw std::invalid_argument("need one index and scale per trajectory");
             s.apply_batched_mat(q, nlow, tab.data(), (uint32_t)tab.shape(0), idx.data(),
                                 scale.data());
           },
           nb::arg("qubits"), nb::arg("nlow"), nb::arg("table"), nb::arg("idx"), nb::arg("scale"))
      .def("apply_batched_pauli",
           [](StateVector &s, uint32_t nlow,
              nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> x,
              nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> z,
              CArr1 ph) {
             uint64_t B = s.size() >> nlow;
             if (x.shape(0) != B || z.shape(0) != B || ph.shape(0) != B)
               throw std::invalid_argument("need one x, z, phase per trajectory");
             s.apply_batched_pauli(nlow, x.data(), z.data(), ph.data());
           },
           nb::arg("nlow"), nb::arg("x"), nb::arg("z"), nb::arg("phase"))
      .def("apply_batched_project",
           [](StateVector &s, uint32_t nlow, uint64_t qmask,
              nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> pat) {
             if (pat.shape(0) != (s.size() >> nlow))
               throw std::invalid_argument("need one pattern per trajectory");
             s.apply_batched_project(nlow, qmask, pat.data());
           },
           nb::arg("nlow"), nb::arg("qmask"), nb::arg("pattern"))
      .def("apply_batched_reset",
           [](StateVector &s, const reg_t &q, uint32_t nlow,
              nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> u) {
             if (u.shape(0) != (s.size() >> nlow))
               throw std::invalid_argument("need one uniform per trajectory");
             s.apply_batched_reset(q, nlow, u.data());
           },
           nb::arg("qubits"), nb::arg("nlow"), nb::arg("u"))
      .def("batched_rdm",
           [](StateVector &s, const reg_t &q, uint32_t nlow) {
             std::vector<cdouble> r = s.batched_rdm(q, nlow);
             size_t D = size_t(1) << q.size(), B = r.size() / (D * D);
             cdouble *buf = new cdouble[r.size()];
             std::copy(r.begin(), r.end(), buf);
             nb::capsule owner(buf, [](void *p) noexcept { delete[] (cdouble *)p; });
             return nb::ndarray<nb::numpy, cdouble, nb::ndim<3>>(buf, {B, D, D}, owner);
           },
           nb::arg("qubits"), nb::arg("nlow"))
      .def("sample_batched",
           [](StateVector &s, uint32_t nlow, const std::vector<double> &u) {
             std::vector<uint64_t> r = s.sample_batched(nlow, u);
             uint64_t *buf = new uint64_t[r.size()];
             std::copy(r.begin(), r.end(), buf);
             nb::capsule owner(buf, [](void *p) noexcept { delete[] (uint64_t *)p; });
             return nb::ndarray<nb::numpy, uint64_t, nb::ndim<1>>(buf, {r.size()}, owner);
           },
           nb::arg("nlow"), nb::arg("u"))
      .def("flush", &StateVector::flush)
      .def("synchronize", &StateVector::synchronize);
}
