"""Batched-trajectory GPU primitives vs numpy (complex128 reference)."""
import numpy as np
import pytest

from aer_metal.statevector import MetalStateVector


def rand_state(rng, n):
    v = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    return v / np.linalg.norm(v)


def rand_batch(rng, nlow, b):
    return np.concatenate([rand_state(rng, nlow) for _ in range(1 << b)])


def apply_np(psi, nlow, qubits, M):
    """M (row-major, qubits[0] = LSB) on one nlow-qubit state."""
    k = len(qubits)
    T = psi.reshape([2] * nlow)
    axes = [nlow - 1 - q for q in reversed(qubits)]  # big-endian over qubits
    T = np.moveaxis(T, axes, list(range(k)))
    sh = T.shape
    T = (M @ T.reshape(1 << k, -1)).reshape(sh)
    return np.moveaxis(T, list(range(k)), axes).ravel()


def test_copy_tiled():
    rng = np.random.default_rng(1)
    src = MetalStateVector(4, rand_state(rng, 4))
    dst = MetalStateVector(7)
    dst.copy_tiled(src)
    np.testing.assert_allclose(dst.to_numpy(), np.tile(src.to_numpy(), 8), atol=0)


@pytest.mark.parametrize("K", [1, 2, 3, 4])
@pytest.mark.parametrize("nlow,b", [(5, 3), (13, 2)])
def test_batched_mat(K, nlow, b):
    rng = np.random.default_rng(K * 100 + nlow)
    B = 1 << b
    psi = rand_batch(rng, nlow, b)
    qubits = list(rng.permutation(nlow)[:K])
    D = 1 << K
    tab = rng.normal(size=(3, D, D)) + 1j * rng.normal(size=(3, D, D))
    idx = rng.integers(-1, 3, size=B)
    scale = rng.uniform(0.5, 2.0, size=B)
    sv = MetalStateVector(nlow + b, psi)
    sv.apply_batched_mat(qubits, nlow, tab, idx, scale)
    got = sv.to_numpy()
    M = 1 << nlow
    for s in range(B):
        ref = psi[s * M:(s + 1) * M]
        if idx[s] >= 0:
            ref = scale[s] * apply_np(ref, nlow, qubits, tab[idx[s]])
        np.testing.assert_allclose(got[s * M:(s + 1) * M], ref, atol=2e-5 * np.abs(ref).max() * D)


def test_batched_pauli():
    rng = np.random.default_rng(7)
    nlow, b = 6, 4
    B, M = 1 << b, 1 << nlow
    psi = rand_batch(rng, nlow, b)
    x = rng.integers(0, M, size=B).astype(np.uint64)
    z = rng.integers(0, M, size=B).astype(np.uint64)
    x[0] = 0
    ph = np.exp(1j * rng.uniform(0, 6.3, size=B)) * rng.uniform(0.5, 2, size=B)
    sv = MetalStateVector(nlow + b, psi)
    sv.apply_batched_pauli(nlow, x, z, ph)
    got = sv.to_numpy()
    for s in range(B):
        ref = np.zeros(M, dtype=complex)
        for i in range(M):
            sign = -1 if bin(i & int(z[s])).count("1") & 1 else 1
            ref[i ^ int(x[s])] = ph[s] * sign * psi[s * M + i]
        np.testing.assert_allclose(got[s * M:(s + 1) * M], ref, atol=1e-5)


def test_batched_project():
    rng = np.random.default_rng(8)
    nlow, b = 5, 3
    B, M = 1 << b, 1 << nlow
    psi = rand_batch(rng, nlow, b)
    qmask = 0b10110
    pat = (rng.integers(0, M, size=B) & qmask).astype(np.uint64)
    pat[2] = np.uint64(1 << 63)  # skip
    sv = MetalStateVector(nlow + b, psi)
    sv.apply_batched_project(nlow, qmask, pat)
    got = sv.to_numpy()
    for s in range(B):
        i = np.arange(M)
        ref = np.where((i & qmask) == pat[s], psi[s * M:(s + 1) * M], 0)
        if s == 2:
            ref = psi[s * M:(s + 1) * M]
        np.testing.assert_allclose(got[s * M:(s + 1) * M], ref, atol=1e-6)


@pytest.mark.parametrize("K", [1, 2, 3])
@pytest.mark.parametrize("nlow,b", [(4, 3), (12, 5), (16, 1)])
def test_batched_rdm(K, nlow, b):
    rng = np.random.default_rng(K + nlow)
    B, M = 1 << b, 1 << nlow
    psi = rand_batch(rng, nlow, b)
    qubits = [int(q) for q in rng.permutation(nlow)[:K]]
    sv = MetalStateVector(nlow + b, psi)
    rho = sv.batched_rdm(qubits, nlow)
    assert rho.shape == (B, 1 << K, 1 << K)
    one = MetalStateVector(nlow)
    for s in range(B):
        one.set_state(psi[s * M:(s + 1) * M])
        np.testing.assert_allclose(rho[s], one.reduced_density_matrix(qubits), atol=2e-6)


@pytest.mark.parametrize("nlow,b", [(3, 6), (12, 2), (14, 3)])
def test_sample_batched(nlow, b):
    rng = np.random.default_rng(nlow)
    B, M = 1 << b, 1 << nlow
    psi = rand_batch(rng, nlow, b)
    sv = MetalStateVector(nlow + b, psi)
    u = rng.random(B)
    got = sv.sample_batched(nlow, u)
    p = np.abs(sv.to_numpy().astype(np.complex128)) ** 2
    for s in range(B):
        ps = p[s * M:(s + 1) * M]
        c = np.cumsum(ps) / ps.sum()
        exp = int(np.searchsorted(c, u[s], side="right"))
        assert abs(int(got[s]) - exp) <= 1 or abs(c[min(exp, M - 1)] - u[s]) < 1e-6


@pytest.mark.parametrize("M", [1, 2, 3, 4])
@pytest.mark.parametrize("nlow,b", [(5, 4), (16, 2)])
def test_batched_reset(M, nlow, b):
    """GPU reset: outcome by inverse CDF at u[s] of the trajectory's marginal, then
    |0><o| / sqrt(p_o); u[s] < 0 leaves the trajectory untouched."""
    rng = np.random.default_rng(M * 10 + nlow)
    B = 1 << b
    psi = rand_batch(rng, nlow, b)
    qubits = [int(q) for q in rng.permutation(nlow)[:M]]
    u = rng.uniform(0, 1, size=B)
    u[::3] = -1.0
    sv = MetalStateVector(nlow + b, psi)
    sv.apply_batched_reset(qubits, nlow, u)
    got = sv.to_numpy()
    L, D = 1 << nlow, 1 << M
    idx = np.arange(L)
    o_of = sum(((idx >> q) & 1) << k for k, q in enumerate(qubits))
    for s in range(B):
        ref = psi[s * L:(s + 1) * L]
        if u[s] >= 0:
            p = np.bincount(o_of, weights=np.abs(ref) ** 2, minlength=D)
            cum = np.cumsum(p)
            if np.min(np.abs(u[s] * cum[-1] - cum)) < 1e-4:
                continue  # too close to a boundary for float32 to agree
            o = min(int((u[s] * cum[-1] >= cum).sum()), D - 1)
            T = np.zeros((D, D))
            T[0, o] = 1.0
            ref = apply_np(ref, nlow, qubits, T) / np.sqrt(p[o])
        np.testing.assert_allclose(got[s * L:(s + 1) * L], ref, atol=2e-5 * np.abs(ref).max() + 1e-7)


def test_batched_reset_matches_host_path_in_a_batch():
    """Batch.measure(reset=True): GPU path == host path for the same uniforms and mask."""
    import aer_metal.batched as bt

    rng = np.random.default_rng(3)
    nlow, b = 6, 5
    psi = rand_batch(rng, nlow, b)
    mask = rng.uniform(size=1 << b) < 0.5
    out = []
    old = bt.GPU_RESET
    try:
        for gpu in (False, True):
            bt.GPU_RESET = gpu
            batch = bt.Batch(MetalStateVector(nlow), nlow, b, 0,
                             bt.TrajectoryRNG(11, np.arange(1 << b)))
            batch.sv.set_state(psi)
            batch.measure([1, 4], [], True, mask)
            batch.measure([0, 2, 3, 5, 1], [], True, None)  # two groups (4 + 1 qubits)
            out.append(batch.sv.to_numpy())
    finally:
        bt.GPU_RESET = old
    np.testing.assert_allclose(out[1], out[0], atol=1e-5)
