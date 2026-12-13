"""Unit and numerical verification suite for PME (runs via pytest or directly)."""

from __future__ import annotations

from fractions import Fraction
import unittest
import numpy as np

from pme import GatedDeltaAlgebra, Mamba3ComplexAlgebra, PMETree


def _mat_mul_q(A, B):
    m, k, n = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][r] * B[r][j] for r in range(k)) for j in range(n)] for i in range(m)]


def _mat_add_q(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def _mat_sub_q(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def _transpose_q(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def _unit_lower_solve_q(L, rhs):
    m, cols = len(L), len(rhs[0])
    x = [[Fraction(0) for _ in range(cols)] for _ in range(m)]
    for j in range(m):
        assert L[j][j] == Fraction(1)
        for c in range(cols):
            acc = rhs[j][c]
            for i in range(j):
                acc -= L[j][i] * x[i][c]
            x[j][c] = acc
    return x


def _gdn_seq(alpha, beta, K, V, s0, skip=None):
    S = s0.copy()
    for t in range(len(alpha)):
        if skip is not None and skip[0] <= t <= skip[1]:
            continue
        k = K[t]
        S = alpha[t] * (S - beta[t] * np.outer(k, k @ S)) + beta[t] * np.outer(k, V[t])
    return S


def _m3_seq(alpha, delta, beta, gamma, kc, V, skip=None):
    X = np.zeros((kc.shape[1], V.shape[1]), dtype=np.complex128)
    prev = -1
    for t in range(len(alpha)):
        if skip is not None and skip[0] <= t <= skip[1]:
            continue
        eneg = np.exp(-1j * delta[t])
        X = (alpha[t] * eneg)[:, None] * X + gamma[t] * np.outer(kc[t], V[t])
        if prev >= 0:
            X = X + (beta[t] * eneg)[:, None] * np.outer(kc[prev], V[prev])
        prev = t
    return X


class TestPME(unittest.TestCase):
    def test_wy_exact_rational_under_singularities(self) -> None:
        """Proposition 3 WY rebuild matches sequential products to exact 0/1 over Q."""
        rng = np.random.default_rng(2026)
        m, d, dv = 7, 5, 3
        alpha = [Fraction(int(rng.integers(1, 9)), 10) for _ in range(m)]
        beta = [Fraction(int(rng.integers(1, 19)), 10) for _ in range(m)]
        alpha[2] = Fraction(0)  # rank-0 hard forget reset
        beta[4] = Fraction(1)   # rank-(d-1) exact erasure
        beta[5] = Fraction(2)   # reflection boundary

        K = [[Fraction(int(rng.integers(-4, 5)), 5) for _ in range(d)] for _ in range(m)]
        K[4] = [Fraction(3, 5), Fraction(4, 5), Fraction(0), Fraction(0), Fraction(0)]
        V = [[Fraction(int(rng.integers(-5, 6)), 4) for _ in range(dv)] for _ in range(m)]

        I_d = [[Fraction(1 if i == j else 0) for j in range(d)] for i in range(d)]
        A_seq = [row[:] for row in I_d]
        B_seq = [[Fraction(0) for _ in range(dv)] for _ in range(d)]
        for i in range(m):
            kk = [[K[i][r] * K[i][c] for c in range(d)] for r in range(d)]
            Ai = [[alpha[i] * (I_d[r][c] - beta[i] * kk[r][c]) for c in range(d)] for r in range(d)]
            Bi = [[beta[i] * K[i][r] * V[i][c] for c in range(dv)] for r in range(d)]
            A_seq = _mat_mul_q(Ai, A_seq)
            B_seq = _mat_add_q(_mat_mul_q(Ai, B_seq), Bi)

        P = [[Fraction(0) for _ in range(m)] for _ in range(m)]
        Pp = [[Fraction(0) for _ in range(m)] for _ in range(m)]
        for j in range(1, m):
            aj = alpha[j - 1]
            for i in range(j - 1):
                P[j][i] = P[j - 1][i] * aj
                Pp[j][i] = Pp[j - 1][i] * aj
            P[j][j - 1] = aj
            Pp[j][j - 1] = Fraction(1)

        pi = [Fraction(1)]
        for a in alpha:
            pi.append(pi[-1] * a)
        sig = [Fraction(1) for _ in range(m)]
        for i in range(m - 2, -1, -1):
            sig[i] = sig[i + 1] * alpha[i + 1]

        KK = [[sum(K[j][c] * K[i][c] for c in range(d)) for i in range(m)] for j in range(m)]
        L = [[Fraction(1 if j == i else 0) + (beta[j] * P[j][i] * KK[j][i] if j > i else Fraction(0))
              for i in range(m)] for j in range(m)]
        YA = _unit_lower_solve_q(L, [[beta[j] * pi[j] * K[j][c] for c in range(d)] for j in range(m)])
        MB = [[(beta[j] * Pp[j][i] * KK[j][i] if j > i else Fraction(0)) for i in range(m)] for j in range(m)]
        ZB = _unit_lower_solve_q(L, _mat_mul_q(MB, [[beta[i] * V[i][c] for c in range(dv)] for i in range(m)]))
        U = [[sig[i] * alpha[i] * K[i][c] for c in range(d)] for i in range(m)]

        A_wy = _mat_sub_q([[pi[m] * I_d[r][c] for c in range(d)] for r in range(d)], _mat_mul_q(_transpose_q(U), YA))
        B_wy = _mat_sub_q(
            _mat_mul_q(_transpose_q([[sig[i] * beta[i] * K[i][c] for c in range(d)] for i in range(m)]), V),
            _mat_mul_q(_transpose_q(U), ZB),
        )
        self.assertEqual(A_wy, A_seq)
        self.assertEqual(B_wy, B_seq)

    def test_gdn_prime_geometry_singularities_and_nan_isolation(self) -> None:
        rng = np.random.default_rng(1337)
        T, d, dv = 307, 13, 7
        a = rng.uniform(0.5, 1.0, T)
        b = rng.uniform(0.0, 2.0, T)
        K = rng.normal(size=(T, d))
        K /= np.linalg.norm(K, axis=1, keepdims=True)
        V = rng.normal(size=(T, dv))
        s0 = rng.normal(size=(d, dv))

        a[19] = 0.0
        a[23] = 2.0 ** -1050
        b[41] = 1.0
        b[42] = 1.0 - 1e-15

        alg = GatedDeltaAlgebra(a, b, K, V)
        full_ref = _gdn_seq(a, b, K, V, s0)
        for C in (1, 7, 17, 64):
            for br in (2, 4):
                tree = PMETree(alg, chunk_size=C, branching=br)
                self.assertLess(np.linalg.norm(tree.state(s0) - full_ref) / np.linalg.norm(full_ref), 1e-13)
                for l, r in [(0, 0), (19, 19), (41, 42), (63, 64), (60, 250), (306, 306)]:
                    ref = _gdn_seq(a, b, K, V, s0, skip=(l, r))
                    got = tree.excise(l, r, s0=s0)
                    self.assertLess(np.linalg.norm(got - ref) / np.linalg.norm(ref), 1e-13)

        # Excising NaN/Inf-corrupted tokens recovers finite exact state
        V_bad = V.copy()
        V_bad[100], V_bad[101] = np.nan, np.inf
        with np.errstate(invalid="ignore", over="ignore"):
            tree_bad = PMETree(GatedDeltaAlgebra(a, b, K, V_bad), chunk_size=17, branching=4)
        got_clean = tree_bad.excise(100, 101, s0=s0)
        ref_clean = _gdn_seq(a, b, K, V_bad, s0, skip=(100, 101))
        self.assertTrue(np.isfinite(got_clean).all())
        self.assertLess(np.linalg.norm(got_clean - ref_clean) / np.linalg.norm(ref_clean), 1e-13)

    def test_mamba3_trapezoid_boundary_rebinding(self) -> None:
        rng = np.random.default_rng(42)
        T, N2, P = 301, 8, 5
        alpha = np.exp(-rng.uniform(0.01, 0.25, T))
        alpha[50] = 1e-18
        delta = rng.normal(scale=0.3, size=(T, N2))
        trap = 1.0 / (1.0 + np.exp(-rng.normal(size=T)))
        dt = rng.uniform(0.05, 0.4, T)
        beta = (1.0 - trap) * dt * alpha
        gamma = trap * dt
        kc = rng.normal(size=(T, N2)) + 1j * rng.normal(size=(T, N2))
        V = rng.normal(size=(T, P))

        alg = Mamba3ComplexAlgebra(alpha, delta, beta, gamma, kc, V)
        max_no_fix = 0.0
        for C in (1, 7, 64):
            tree = PMETree(alg, chunk_size=C, branching=4)
            for l, r in [(0, 0), (49, 51), (63, 64), (60, 250), (1, 299), (300, 300)]:
                ref = _m3_seq(alpha, delta, beta, gamma, kc, V, skip=(l, r))
                got = tree.excise(l, r, boundary_fix=True)
                self.assertLess(np.linalg.norm(got - ref) / np.linalg.norm(ref), 1e-13)
                if 0 < l and r + 1 < T:
                    bad = tree.excise(l, r, boundary_fix=False)
                    max_no_fix = max(max_no_fix, float(np.linalg.norm(bad - ref) / np.linalg.norm(ref)))
        self.assertGreater(max_no_fix, 1e-2)

    def test_update_leaves_random_access(self) -> None:
        rng = np.random.default_rng(7)
        T, d, dv = 128, 8, 6
        a = rng.uniform(0.7, 0.99, T)
        b = rng.uniform(0.1, 1.5, T)
        K = rng.normal(size=(T, d))
        K /= np.linalg.norm(K, axis=1, keepdims=True)
        V = rng.normal(size=(T, dv))
        s0 = np.zeros((d, dv))

        alg = GatedDeltaAlgebra(a, b, K, V)
        tree = PMETree(alg, chunk_size=1, branching=4)
        # Replace leaves 10 and 95 with new random values
        V_mod = V.copy()
        V_mod[10] = rng.normal(size=dv)
        V_mod[95] = rng.normal(size=dv)
        alg_mod = GatedDeltaAlgebra(a, b, K, V_mod)
        got = tree.update_leaves({10: alg_mod.leaf([10], [9]), 95: alg_mod.leaf([95], [94])}, s0=s0)
        ref = _gdn_seq(a, b, K, V_mod, s0)
        self.assertLess(np.linalg.norm(got - ref) / np.linalg.norm(ref), 1e-13)

    def test_table1_storage_and_worked_2x2_trace(self) -> None:
        d, dv, br = 32, 32, 4
        expected = {1: 2730.7, 16: 236.7, 64: 108.7, 128: 87.3, 256: 76.7}
        for C, exp_val in expected.items():
            tot = (0.0 if C == 1 else (d + dv + 2)) + (br / (br - 1)) * (d * d + d * dv) / C
            self.assertAlmostEqual(round(tot, 1), exp_val, places=1)

        s0 = np.array([10, 20])
        A1, B1 = np.array([[2, 0], [0, 1]]), np.array([1, 2])
        A2 = np.array([[1, 0], [0, 0]])
        A3, B3 = np.array([[1, 1], [0, 3]]), np.array([4, 5])
        self.assertEqual(int(round(np.linalg.det(A2))), 0)
        self.assertEqual(list((A3 @ A1) @ s0 + (A3 @ B1 + B3)), [47, 71])


if __name__ == "__main__":
    unittest.main(verbosity=2)
