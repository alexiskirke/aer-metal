"""M1: core kernels vs an independent complex128 numpy reference."""
import numpy as np
import pytest

from aer_metal import MetalStateVector
import reference as ref

ATOL = 2e-5  # float32 GPU state vs float64 reference, small n


def close(sv, psi, atol=ATOL):
    got = sv.to_numpy()
    assert got.dtype == np.complex64
    np.testing.assert_allclose(got, psi, atol=atol, rtol=0)


def random_start(n, rng):
    psi = ref.random_state(1 << n, rng)
    sv = MetalStateVector(n, psi)
    return sv, psi


def test_roundtrip_and_basis():
    rng = np.random.default_rng(1)
    for n in (1, 2, 5, 12):
        psi = ref.random_state(1 << n, rng)
        sv = MetalStateVector(n, psi)
        close(sv, psi, atol=1e-7)
        sv.set_state(psi.astype(np.complex64))
        close(sv, psi, atol=1e-7)
        sv.set_basis((1 << n) - 1)
        e = np.zeros(1 << n, complex)
        e[-1] = 1
        close(sv, e, atol=0)
    sv = MetalStateVector(4)
    e = np.zeros(16, complex)
    e[0] = 1
    close(sv, e, atol=0)


@pytest.mark.parametrize("K", [1, 2, 3, 4, 5, 6, 7, 8])
def test_dense_matrix_all_placements(K):
    rng = np.random.default_rng(10 + K)
    n = max(K + 2, 6)
    for trial in range(6):
        sv, psi = random_start(n, rng)
        qubits = list(rng.permutation(n)[:K])
        U = ref.random_unitary(1 << K, rng)
        sv.apply_matrix(qubits, U)
        psi = ref.apply_matrix(psi, n, qubits, U)
        close(sv, psi)


@pytest.mark.parametrize("K,nc", [(1, 1), (1, 3), (2, 1), (2, 2), (3, 2), (6, 1)])
def test_controlled_matrix(K, nc):
    rng = np.random.default_rng(100 + K * 10 + nc)
    n = K + nc + 2
    for trial in range(5):
        sv, psi = random_start(n, rng)
        perm = list(rng.permutation(n))
        qubits, controls = perm[:K], perm[K:K + nc]
        U = ref.random_unitary(1 << K, rng)
        sv.apply_matrix(qubits, U, controls)
        psi = ref.apply_matrix(psi, n, qubits, U, controls)
        close(sv, psi)


@pytest.mark.parametrize("K", [0, 1, 2, 3, 5, 9])
def test_diagonal(K):
    rng = np.random.default_rng(200 + K)
    n = max(K + 1, 5)
    sv, psi = random_start(n, rng)
    qubits = list(rng.permutation(n)[:K])
    d = np.exp(1j * rng.uniform(0, 2 * np.pi, 1 << K))
    sv.apply_diagonal(qubits, d)
    psi = ref.apply_matrix(psi, n, qubits, np.diag(d))
    close(sv, psi)


@pytest.mark.parametrize("nc", [0, 1, 2, 4])
def test_mcx_mcy_mcz_mcphase_mcswap_mcu(nc):
    rng = np.random.default_rng(300 + nc)
    n = nc + 4
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1, -1])
    SW = ref.permutation_matrix(4, [(1, 2)])
    for trial in range(4):
        perm = [int(q) for q in rng.permutation(n)]
        ctrl, t, t2 = perm[:nc], perm[nc], perm[nc + 1]

        sv, psi = random_start(n, rng)
        sv.apply_mcx(ctrl, t)
        close(sv, ref.apply_matrix(psi, n, [t], X, ctrl))

        sv, psi = random_start(n, rng)
        sv.apply_mcy(ctrl, t)
        close(sv, ref.apply_matrix(psi, n, [t], Y, ctrl))

        sv, psi = random_start(n, rng)
        sv.apply_mcz(ctrl, t)
        close(sv, ref.apply_matrix(psi, n, [t], Z, ctrl))

        lam = rng.uniform(0, 2 * np.pi)
        sv, psi = random_start(n, rng)
        sv.apply_mcphase(ctrl + [t], np.exp(1j * lam))
        close(sv, ref.apply_matrix(psi, n, [t], np.diag([1, np.exp(1j * lam)]), ctrl))

        sv, psi = random_start(n, rng)
        sv.apply_mcswap(ctrl, t, t2)
        close(sv, ref.apply_matrix(psi, n, [t, t2], SW, ctrl))

        U = ref.random_unitary(2, rng)
        sv, psi = random_start(n, rng)
        sv.apply_mcu(ctrl, t, U)
        close(sv, ref.apply_matrix(psi, n, [t], U, ctrl))


@pytest.mark.parametrize("K", [2, 3, 4])
def test_permutation(K):
    rng = np.random.default_rng(400 + K)
    n = K + 3
    D = 1 << K
    sv, psi = random_start(n, rng)
    qubits = [int(q) for q in rng.permutation(n)[:K]]
    pairs = []
    for _ in range(D):
        a, b = rng.choice(D, 2, replace=False)
        pairs.append((int(a), int(b)))
    sv.apply_permutation(qubits, pairs)
    psi = ref.apply_matrix(psi, n, qubits, ref.permutation_matrix(D, pairs))
    close(sv, psi)


@pytest.mark.parametrize("K", [1, 2, 4])
def test_initialize_component(K):
    rng = np.random.default_rng(500 + K)
    n = K + 3
    perm = [int(q) for q in rng.permutation(n)]
    targets, others = perm[:K], perm[K:]
    sv = MetalStateVector(n)
    psi = np.zeros(1 << n, complex)
    psi[0] = 1
    U = ref.random_unitary(1 << len(others), rng)
    sv.apply_matrix(others, U)
    psi = ref.apply_matrix(psi, n, others, U)
    v = ref.random_state(1 << K, rng)
    sv.initialize_component(targets, v)
    psi = ref.apply_matrix(psi, n, targets, ref.unitary_with_first_column(v, rng))
    close(sv, psi)


@pytest.mark.parametrize("n", [1, 3, 8, 14, 20])
def test_norm_and_probabilities(n):
    rng = np.random.default_rng(600 + n)
    sv, psi = random_start(n, rng)
    assert abs(sv.norm() - 1.0) < 1e-6
    np.testing.assert_allclose(sv.probabilities(), np.abs(psi) ** 2, atol=1e-6)
    p = np.abs(psi.reshape([2] * n)) ** 2
    for m in range(1, min(n, 4) + 1):
        qubits = [int(q) for q in rng.permutation(n)[:m]]
        # reference: marginal with qubits[0] the LSB of the outcome index
        axes_keep = [n - 1 - q for q in reversed(qubits)]
        marg = np.moveaxis(p, axes_keep, list(range(m))).reshape(1 << m, -1).sum(1)
        np.testing.assert_allclose(sv.probabilities(qubits), marg, atol=1e-6)
    # scaled state: norm reflects it
    sv.set_state(2.0 * psi)
    assert abs(sv.norm() - 4.0) < 1e-5


def test_errors():
    sv = MetalStateVector(3)
    with pytest.raises(ValueError):
        sv.apply_matrix([0, 0], np.eye(4))
    with pytest.raises(ValueError):
        sv.apply_matrix([3], np.eye(2))
    with pytest.raises(ValueError):
        sv.apply_matrix([0], np.eye(4))
    with pytest.raises(ValueError):
        sv.set_state(np.zeros(4))
