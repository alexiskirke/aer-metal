"""Independent complex128 numpy reference (tensordot based, no index tricks)."""
import numpy as np


def apply_matrix(psi, n, qubits, M, controls=()):
    qubits = list(qubits) + list(controls)
    M = np.asarray(M, dtype=complex)
    if controls:
        D = M.shape[0]
        C = 1 << len(controls)
        full = np.eye(D * C, dtype=complex)
        full[(C - 1) * D:, (C - 1) * D:] = M
        M = full
    k = len(qubits)
    t = psi.reshape([2] * n)
    Mr = M.reshape([2] * (2 * k))
    # row/col axes of Mr are (bit k-1 ... bit 0); psi axis for qubit q is n-1-q
    psi_axes = [n - 1 - qubits[k - 1 - a] for a in range(k)]
    out = np.tensordot(Mr, t, axes=(list(range(k, 2 * k)), psi_axes))
    out = np.moveaxis(out, list(range(k)), psi_axes)
    return out.reshape(-1)


def random_unitary(D, rng):
    z = (rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def random_state(N, rng):
    v = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    return v / np.linalg.norm(v)


def unitary_with_first_column(v, rng):
    D = len(v)
    z = rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D))
    z[:, 0] = v
    q, r = np.linalg.qr(z)
    q = q * (np.diag(r) / np.abs(np.diag(r)))
    # q[:,0] = v * phase; fix the phase
    ph = np.vdot(q[:, 0], v)
    q[:, 0] *= ph / abs(ph)
    return q


def permutation_matrix(D, pairs):
    R = np.eye(D, dtype=complex)
    for a, b in pairs:
        R[[a, b]] = R[[b, a]]
    return R


def fidelity(a, b):
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    return abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real)
