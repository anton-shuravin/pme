"""Prefix-Monoid Excision (PME): division-free context removal for affine SSMs."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Protocol, Sequence, Tuple
import numpy as np

Operator = Tuple[np.ndarray, np.ndarray]


class OperatorAlgebra(Protocol):
    """Unital left-acting affine endomorphism algebra (R x S, o, e)."""

    T: int
    reads_prev: bool

    def ident(self) -> Operator: ...
    def compose(self, hi: Operator, lo: Operator) -> Operator: ...
    def leaf(self, toks: Sequence[int], preds: Sequence[int]) -> Operator: ...
    def act(self, op: Operator, s0: Optional[np.ndarray] = None) -> np.ndarray: ...


def wy_chunk_operator(
    alpha: np.ndarray,
    beta: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
) -> Operator:
    """Compute exact chunk operator (A, B) via division-free unit-triangular WY solve.

    Solves L Y_A = diag(beta * pi) K and L Z_B = diag(beta)(P+ * K K^T) diag(beta) V
    by forward substitution over unit-lower-triangular L = I + Gamma (det L = 1).
    Valid at arbitrary singular gates (alpha_i = 0 or beta_j = 1).
    """
    m, d = K.shape
    dv = V.shape[1]
    dtype = K.dtype
    if m == 0:
        return np.eye(d, dtype=dtype), np.zeros((d, dv), dtype=dtype)

    # Interval decay products in O(m^2) with zero divisions:
    #   P[j, i]  = prod_{r=i}^{j-1} alpha[r]
    #   Pp[j, i] = prod_{r=i+1}^{j-1} alpha[r]
    P = np.zeros((m, m), dtype=dtype)
    Pp = np.zeros((m, m), dtype=dtype)
    for j in range(1, m):
        aj = alpha[j - 1]
        if j > 1:
            P[j, : j - 1] = P[j - 1, : j - 1] * aj
            Pp[j, : j - 1] = Pp[j - 1, : j - 1] * aj
        P[j, j - 1] = aj
        Pp[j, j - 1] = 1.0

    ones = np.ones(1, dtype=dtype)
    pi = np.concatenate([ones, np.cumprod(alpha)])
    sig = np.concatenate([np.cumprod(alpha[1:][::-1])[::-1], ones])

    KK = K @ K.T
    L = np.eye(m, dtype=dtype) + np.tril(beta[:, None] * P * KK, -1)

    def fwd_sub(rhs: np.ndarray) -> np.ndarray:
        x = np.empty_like(rhs)
        x[0] = rhs[0]
        for j in range(1, m):
            x[j] = rhs[j] - L[j, :j] @ x[:j]
        return x

    YA = fwd_sub((beta * pi[:m])[:, None] * K)
    RB = (beta[:, None] * np.tril(Pp * KK, -1)) @ (beta[:, None] * V)
    ZB = fwd_sub(RB)

    U = (sig * alpha)[:, None] * K
    A = pi[m] * np.eye(d, dtype=dtype) - U.T @ YA
    B = ((sig * beta)[:, None] * K).T @ V - U.T @ ZB
    return A, B


class GatedDeltaAlgebra:
    """Dense M_d(R) semidirect monoid for Gated DeltaNet transitions."""

    reads_prev: bool = False

    def __init__(
        self,
        alpha: np.ndarray,
        beta: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
        dtype: np.dtype | type = np.float64,
    ) -> None:
        self.alpha = np.asarray(alpha, dtype=dtype)
        self.beta = np.asarray(beta, dtype=dtype)
        self.K = np.asarray(K, dtype=dtype)
        self.V = np.asarray(V, dtype=dtype)
        if self.K.ndim != 2 or self.V.ndim != 2:
            raise ValueError("K and V must be 2D arrays [T, d] and [T, dv].")
        self.T, self.d = self.K.shape
        self.dv = self.V.shape[1]
        if self.alpha.shape != (self.T,) or self.beta.shape != (self.T,) or self.V.shape[0] != self.T:
            raise ValueError("Inconsistent sequence lengths across (alpha, beta, K, V).")
        self.dtype = np.dtype(dtype)

    def ident(self) -> Operator:
        return np.eye(self.d, dtype=self.dtype), np.zeros((self.d, self.dv), dtype=self.dtype)

    def compose(self, hi: Operator, lo: Operator) -> Operator:
        return hi[0] @ lo[0], hi[0] @ lo[1] + hi[1]

    def leaf(self, toks: Sequence[int], preds: Sequence[int]) -> Operator:
        if not toks:
            return self.ident()
        idx = np.asarray(toks, dtype=np.intp)
        return wy_chunk_operator(self.alpha[idx], self.beta[idx], self.K[idx], self.V[idx])

    def act(self, op: Operator, s0: Optional[np.ndarray] = None) -> np.ndarray:
        return op[1].copy() if s0 is None else op[0] @ s0 + op[1]


class Mamba3ComplexAlgebra:
    """Complex diagonal C^{N/2} monoid for Mamba-3 SISO in the rotating frame.

    Step t depends on both x_t and predecessor x_{p(t)} due to trapezoidal
    discretization; excising [l, r] re-binds p(r+1) <- l-1.
    """

    reads_prev: bool = True

    def __init__(
        self,
        alpha: np.ndarray,
        delta: np.ndarray,
        beta: np.ndarray,
        gamma: np.ndarray,
        K_complex: np.ndarray,
        V: np.ndarray,
        dtype: np.dtype | type = np.complex128,
    ) -> None:
        self.dtype = np.dtype(dtype)
        self.eneg = np.exp(-1j * np.asarray(delta, dtype=np.float64)).astype(self.dtype)
        self.a = np.asarray(alpha, dtype=np.float64)[:, None].astype(self.dtype) * self.eneg
        self.beta = np.asarray(beta, dtype=self.dtype)
        self.gamma = np.asarray(gamma, dtype=self.dtype)
        self.kc = np.asarray(K_complex, dtype=self.dtype)
        self.v = np.asarray(V, dtype=self.dtype)
        self.T, self.N2 = self.kc.shape
        self.P = self.v.shape[1]

    def ident(self) -> Operator:
        return np.ones(self.N2, dtype=self.dtype), np.zeros((self.N2, self.P), dtype=self.dtype)

    def compose(self, hi: Operator, lo: Operator) -> Operator:
        return hi[0] * lo[0], hi[0][:, None] * lo[1] + hi[1]

    def leaf(self, toks: Sequence[int], preds: Sequence[int]) -> Operator:
        if not toks:
            return self.ident()
        idx = np.asarray(toks, dtype=np.intp)
        pidx = np.asarray(preds, dtype=np.intp)
        a_c = self.a[idx]
        ones = np.ones((1, self.N2), dtype=self.dtype)
        rev = np.cumprod(np.concatenate([a_c, ones], axis=0)[::-1], axis=0)[::-1]
        A, sig = rev[0], rev[1:]

        B = (sig * self.gamma[idx, None] * self.kc[idx]).T @ self.v[idx]
        valid = pidx >= 0
        if np.any(valid):
            p_safe = np.maximum(pidx, 0)
            w_prev = sig * valid.astype(self.dtype)[:, None] * self.beta[idx, None] * self.eneg[idx] * self.kc[p_safe]
            B = B + w_prev.T @ self.v[p_safe]
        return A, B

    def act(self, op: Operator, s0: Optional[np.ndarray] = None) -> np.ndarray:
        return op[1].copy() if s0 is None else op[0][:, None] * s0 + op[1]


class PMETree:
    """Balanced b-ary segment tree for O(b log_b(K/C)) division-free span excision."""

    def __init__(
        self,
        algebra: OperatorAlgebra,
        chunk_size: int = 64,
        branching: int = 4,
    ) -> None:
        if chunk_size < 1 or branching < 2:
            raise ValueError("Require chunk_size >= 1 and branching >= 2.")
        self.alg = algebra
        self.T = algebra.T
        self.C = chunk_size
        self.b = branching
        self.M = (self.T + self.C - 1) // self.C

        height = 0
        while self.b ** height < self.M:
            height += 1
        self.L = max(height, 1)

        leaves = [
            self.alg.leaf(toks := list(range(c * self.C, min((c + 1) * self.C, self.T))), [t - 1 for t in toks])
            for c in range(self.M)
        ]
        leaves.extend(self.alg.ident() for _ in range(self.b ** self.L - self.M))

        self.levels = [leaves]
        for _ in range(self.L):
            prev = self.levels[-1]
            nxt = []
            for i in range(0, len(prev), self.b):
                acc = prev[i]
                for j in range(1, self.b):
                    acc = self.alg.compose(prev[i + j], acc)
                nxt.append(acc)
            self.levels.append(nxt)

        self._overlay: Dict[Tuple[int, int], Operator] = {}
        self.last_products: int = 0

    def _node(self, lv: int, idx: int) -> Operator:
        return self._overlay.get((lv, idx), self.levels[lv][idx])

    def root(self) -> Operator:
        return self._node(self.L, 0)

    def state(self, s0: Optional[np.ndarray] = None) -> np.ndarray:
        """Evaluate the base (unexcised) tree on initial state s0."""
        return self.alg.act(self.levels[self.L][0], s0)

    def excise(
        self,
        l: int,
        r: int,
        s0: Optional[np.ndarray] = None,
        *,
        boundary_fix: bool = True,
    ) -> np.ndarray:
        """Return counterfactual state with inclusive span [l, r] removed.

        Writes into a temporary overlay; the base tree is not mutated.
        """
        if not (0 <= l <= r < self.T):
            raise ValueError(f"Span [{l}, {r}] out of range for T={self.T}.")

        self._overlay = {}
        self.last_products = 0
        C, T, b = self.C, self.T, self.b
        chunk_end = lambda c: min((c + 1) * C, T) - 1

        cl, cr = l // C, r // C
        f_lo = cl if l <= cl * C else cl + 1
        f_hi = cr if r >= chunk_end(cr) else cr - 1
        touch = {c for c in (cl, cr) if not (f_lo <= c <= f_hi)}
        if self.alg.reads_prev and r + 1 < T:
            touch.add((r + 1) // C)

        def pred(t: int) -> int:
            return (l - 1) if (boundary_fix and t == r + 1) else (t - 1)

        def rec(lv: int, idx: int) -> None:
            lo = idx * (b ** lv)
            hi = (idx + 1) * (b ** lv) - 1
            if f_lo <= f_hi and lo >= f_lo and hi <= f_hi:
                self._overlay[(lv, idx)] = self.alg.ident()
                return
            hit_cov = f_lo <= f_hi and not (hi < f_lo or lo > f_hi)
            hit_touch = any(lo <= c <= hi for c in touch)
            if not (hit_cov or hit_touch):
                return
            if lv == 0:
                toks = [t for t in range(lo * C, chunk_end(lo) + 1) if not (l <= t <= r)]
                self._overlay[(0, idx)] = self.alg.leaf(toks, [pred(t) for t in toks])
                return
            for j in range(b):
                rec(lv - 1, idx * b + j)
            acc = self._node(lv - 1, idx * b)
            for j in range(1, b):
                acc = self.alg.compose(self._node(lv - 1, idx * b + j), acc)
                self.last_products += 1
            self._overlay[(lv, idx)] = acc

        rec(self.L, 0)
        return self.alg.act(self.root(), s0)

    def update_leaves(
        self,
        leaf_ops: Mapping[int, Operator],
        s0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Apply arbitrary leaf overrides {leaf_idx: (A, B)} in O(|S| log_b M) products."""
        self._overlay = {}
        self.last_products = 0
        dirty = set()
        for c, op in leaf_ops.items():
            if not (0 <= c < self.M):
                raise ValueError(f"Leaf index {c} out of range for M={self.M}.")
            self._overlay[(0, c)] = op
            dirty.add(c // self.b)

        for lv in range(1, self.L + 1):
            nxt = set()
            for idx in sorted(dirty):
                acc = self._node(lv - 1, idx * self.b)
                for j in range(1, self.b):
                    acc = self.alg.compose(self._node(lv - 1, idx * self.b + j), acc)
                    self.last_products += 1
                self._overlay[(lv, idx)] = acc
                nxt.add(idx // self.b)
            dirty = nxt
        return self.alg.act(self.root(), s0)
