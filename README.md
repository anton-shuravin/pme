# Prefix-Monoid Excision (PME)

**Division-Free Retroactive Context Removal in Singular State Space Models**

Paper: *Prefix-Monoid Excision: Division-Free Context Removal in Singular State Space Models* (Anton Shuravin, 2026) · [X (@RealAntonShur)](https://x.com/RealAntonShur)

---

## The Problem

Linear-recurrent and state space models — **Mamba-2**, **Mamba-3**, **Gated DeltaNet**, **Gated DeltaNet-2**, and **Kimi Linear** — compress long contexts into a fixed-size hidden state via token-dependent affine transitions:

$$S_t = A_t S_{t-1} + B_t, \qquad t \in \{1, \dots, K\}.$$

Constant-size state makes million-token decoding fast, but unlike a Transformer KV-cache, every past token is algebraically entangled inside $S_K$. Removing an arbitrary span $[l, r]$ *after* it has already been absorbed — recovering the counterfactual **never-stored state** — is required across several practical inference workloads:

- **Delayed PII / compliance redaction & prompt-injection removal:** A safety classifier or audit flags sensitive data (credentials, medical/financial records) or an injected instruction *after* it entered a 100K–1M token session.
- **Agentic rollback & tool-output pruning:** A long-horizon coding or research agent ingests a broken stack trace, stale file dump, or failed tool trajectory and needs to revert span $[l, r]$ (`git revert` for recurrent state) without restarting the session.
- **Interactive multi-turn chat editing & counterfactual probing:** A user edits or deletes an earlier turn, or evaluates leave-one-document-out attribution ("state with vs. without span $[l, r]$") without mutating the base context.
- **Selective memory garbage collection:** Clearing outdated context blocks from finite $d \times d_v$ recurrent capacity without numerical blow-up.

### Why Existing Approaches Break

| Method | Arbitrary Post-Hoc $[l, r]$ | Safe at $\det(A_t) = 0$ | Read-Time Overhead | Limitation |
|---|:---:|:---:|---|---|
| **Checkpoint Replay** (Ramesh, 2026) | Yes | Yes | None | $O(K - l)$ serial replay ($>10^6$ steps at $K = 1\text{M}$) |
| **Inverse Unlearning** ($A_t^{-1}$) | Yes | **No** | None | Undefined / diverges at singular delta gates ($\det A_t = 0$) |
| **Receipt Transport** (Ramesh, 2026) | Pre-logged only | Matrix prod. | Per-token dense log | Dense log exceeds state size after 88 tokens; forcing residuals |
| **Unwrite** (Qiao & Hu, Dec 2026) | **No** (read-flagged) | Yes | Extra shadow pass | Must demarcate candidate spans *proactively at read time* |
| **PME$(b, C)$ (this work)** | **Yes (any span)** | **Yes (0 divisions)** | **Tree summary only** | Exact single-layer recovery in $O(b\log_b(K/C))$; multi-layer forcing requires selective refresh |

In gated delta models, singular transitions are not edge cases — they are how the architecture erases stale associations ($\alpha_t = 0 \Rightarrow \mathrm{rank}\,A_t = 0$; $\beta_t = 1 \Rightarrow \det A_t = 0$). On pretrained 24-layer `Gated-Deltanet-1.3B`, real gates reach $\min \alpha_t = 4.30 \times 10^{-16}$, $\min |1 - \beta_t| = 3.15 \times 10^{-4}$ ($\kappa_2(A_t) \le 3.17 \times 10^3$), with up to **11.44%** of tokens in a layer lying within $10^{-2}$ of $\beta = 1$. Any inversion-based method is structurally invalid in this regime.

---

## How PME Works

PME turns static associative prefix scans into a dynamic, division-free excision structure built on three algebraic pieces:

1. **Division-Free Semidirect Monoid:** Token transitions live in $(\mathcal{M}, \circ, e)$ with
   $$(A_2, B_2) \circ (A_1, B_1) = (A_2 A_1,\; A_2 B_1 + B_2), \qquad e = (1_R, 0_{\mathcal{S}}),$$
   requiring neither $A^{-1}$ nor $-B$. Excising any token or maximal covered subtree inside a balanced $b$-ary segment tree simply replaces its node with the identity $e = (I, 0)$ and refreshes $O(\log_b(K/C))$ ancestors:
   ```text
              Root  F'_root = F'_3 o e o F'_1 o F_0        (0 divisions)
                   /           |       |          \
                 F_0         F'_1    F'_2 <- e    F'_3
               [1..4]     e o e o f6 o f5  [9..12]  f16 o f15 o f14 o e
                                          (skipped)
   ```
2. **Chunked PME$(b, C)$ via Unit-Triangular WY Rebuild:** To avoid storing dense $d \times d$ matrices per token, dense operators are stored only at the $\approx \frac{b}{b-1}\frac{K}{C}$ tree nodes while keeping a compact token vector tape $(\alpha_t, \beta_t, k_t, v_t)$. At most two split boundary chunks are rebuilt via forward substitution over a unit-lower-triangular matrix $L = I_m + \Gamma$ ($\det L = 1$ identically — zero divisions even when $\alpha_i = 0$ and $\beta_j = 1$ appear in the same chunk), cutting dense per-token storage by **$25.1\times$** at $C = 64$.
3. **Mamba-3 Trapezoidal Boundary Re-Binding:** In Mamba-3 SISO's rotating complex frame ($\mathbb{C}^{N/2}$), trapezoidal discretization couples token $t$ to its immediate predecessor $p(t) = t - 1$. Exact excision requires neutralizing $[l, r]$ *and* re-binding the single post-gap token $r + 1$ so $p'(r + 1) = l - 1$. Omitting this 1-token fix increases real-model error by **11.8 orders of magnitude** ($2.24 \times 10^{-15} \to 1.42 \times 10^{-3}$).

---

## Verified Guarantees & Receipts

| Check | Scope | Result |
|---|---|---|
| **Lean 4 mechanization** (`Lean 4.36.0`) | 20 theorems: monoid laws, action homomorphism, span excision, direct path-only 4-ary tree excision, Mamba-3 trapezoidal boundary re-binding, 2D rank-collapse determinant proofs, worked $2\times 2$ trace | **20 / 20 verified** (`0 sorry`, `0` custom axioms, `0` warnings) |
| **Exact rational WY oracle** (`fractions.Fraction`) | Simultaneous $\alpha = 0$ (rank 0) and $\beta = 1$ ($\det A = 0$) over $\mathbb{Q}$ | **Exact `0/1` diff** on $A_{\mathrm{chunk}}$ and $B_{\mathrm{chunk}}$ |
| **Pretrained Gated DeltaNet-1.3B** (NVIDIA L4, 24L, BF16, $K=2{,}048$) | Worst-case single-layer excision error across all 24 layers $\times$ 4 heads ($d = 256$) vs. sequential `fp64` oracle | **$6.54 \times 10^{-15}$** (`fp64`) · **$5.14 \times 10^{-6}$** (`fp32`) |
| **Pretrained Mamba-3 SISO 1.5B** (NVIDIA L4, 24L, BF16, $K=2{,}048$) | Worst-case single-layer excision error across all 24 layers $\times$ 64 heads ($N = 128, P = 64$) vs. official step reference | **$2.24 \times 10^{-15}$** (`fp64`) · **$6.31 \times 10^{-6}$** (`complex64`) · **$1.42 \times 10^{-3}$** without boundary fix |

**Scope note:** This repository intentionally provides the clean, dependency-minimal algebraic reference implementation (`NumPy` only), formal Lean 4 proofs, and reproducible verification receipts. Theorem 2 guarantees exact *single-layer* counterfactual recovery; in deep multi-layer stacks, downstream forcing residuals require selective suffix refresh (analyzed in Section 4 of the paper).

---

## Repository Layout

| Path | Description |
|---|---|
| `AffineExcision.lean` | Standalone Lean 4 mechanization (20 theorems, zero external dependencies) |
| `pme.py` | NumPy reference library: `OperatorAlgebra`, `wy_chunk_operator`, `GatedDeltaAlgebra`, `Mamba3ComplexAlgebra`, `PMETree` (`state`, `excise`, `update_leaves`) |
| `tests/test_pme.py` | Unit & numerical suite: exact $\mathbb{Q}$ WY check, prime-geometry / subnormal / NaN-excision tests, Mamba-3 boundary ablation, random-access leaf updates, Table 1 & $2\times 2$ trace |
| `receipts/pme_real_weights_receipts.json` | Raw NVIDIA L4 verification receipt across all 24 layers of pretrained Gated DeltaNet-1.3B and Mamba-3-1.5B |
| `pyproject.toml` | Minimal package definition (`numpy>=1.24`) |

---

## Quickstart

```bash
pip install -e .
```

### 1. Gated DeltaNet (Dense $M_d(\mathbb{R})$ + Singular Gates)

```python
import numpy as np
from pme import GatedDeltaAlgebra, PMETree

T, d, dv = 4096, 32, 32
rng = np.random.default_rng(0)
alpha = rng.uniform(0.7, 0.99, T)
beta = rng.uniform(0.0, 2.0, T)
alpha[100] = 0.0   # exact rank-0 reset (det A = 0)
beta[101] = 1.0    # exact rank-(d-1) delta erasure (det A = 0)
K = rng.normal(size=(T, d))
K /= np.linalg.norm(K, axis=1, keepdims=True)
V = rng.normal(size=(T, dv))

tree = PMETree(GatedDeltaAlgebra(alpha, beta, K, V), chunk_size=64, branching=4)
state_full = tree.state()
state_cf = tree.excise(100, 148)  # non-destructive overlay; O(log_4(T/64)) products, 0 divisions
```

### 2. Mamba-3 SISO (Complex Diagonal $\mathbb{C}^{N/2}$ + Trapezoidal Boundary Re-Binding)

```python
import numpy as np
from pme import Mamba3ComplexAlgebra, PMETree

T, N2, P = 2048, 64, 64
rng = np.random.default_rng(1)
alpha = np.exp(-rng.uniform(0.01, 0.2, T))
delta = rng.normal(scale=0.25, size=(T, N2))
dt = rng.uniform(0.02, 0.2, T)
trap = 1.0 / (1.0 + np.exp(-rng.normal(size=T)))
beta, gamma = (1.0 - trap) * dt * alpha, trap * dt
kc = rng.normal(size=(T, N2)) + 1j * rng.normal(size=(T, N2))
V = rng.normal(size=(T, P))

tree = PMETree(Mamba3ComplexAlgebra(alpha, delta, beta, gamma, kc, V), chunk_size=64, branching=4)
state_cf = tree.excise(600, 640, boundary_fix=True)  # re-binds predecessor p(641) <- 599
```

---

## Reproducing Formal Proofs & Tests

```bash
# 1. Verify all 20 Lean 4 theorems (zero external packages required)
lean AffineExcision.lean

# 2. Run exact rational WY, singular/subnormal/NaN, and Mamba-3 ablation tests
python -m unittest discover -s tests -v
```

---

## Citation

```bibtex
@misc{shuravin2026pme,
  title  = {Prefix-Monoid Excision: Division-Free Context Removal in Singular State Space Models},
  author = {Anton Shuravin},
  year   = {2026},
  url    = {https://github.com/anton-shuravin/pme}
}
```

## License

MIT License — see `LICENSE`.
