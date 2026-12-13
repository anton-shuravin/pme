# Prefix-Monoid Excision (PME)

Reference implementation, Lean 4 proofs, and paper ([PDF](PME_Shuravin_2026.pdf)) for *Prefix-Monoid Excision: Division-Free Context Removal in Singular State Space Models* (Anton Shuravin, 2026). Contact: [@RealAntonShur](https://x.com/RealAntonShur).

## What this solves

Recurrent and linear-attention models (Mamba-2, Mamba-3, Gated DeltaNet, Gated DeltaNet-2, Kimi Linear) fold an entire prompt into a fixed-size state via affine updates:

$$S_t = A_t S_{t-1} + B_t, \qquad t \in \{1, \dots, K\}.$$

Unlike a Transformer KV-cache, tokens cannot be sliced out after ingestion. Removing a span $[l, r]$ retroactively to match the never-stored counterfactual state comes up in four concrete settings:

- **Post-hoc redaction:** a filter or user flags PII, credentials, or a prompt injection after it was already absorbed into a long context.
- **Agent rollback:** reverting a bad tool call, stale file dump, or failed branch in a stateful agent without replaying the suffix.
- **Chat editing and attribution:** deleting an earlier turn or checking how removing span $[l, r]$ changes the final state via a non-destructive overlay.
- **State cleanup:** dropping outdated spans from fixed $d \times d_v$ capacity without hitting singular matrix inverses.

### Comparison with existing deletion methods

| Method | Post-hoc unflagged $[l, r]$ | Safe at $\det(A_t) = 0$ | Read-time cost | Trade-off |
|---|:---:|:---:|---|---|
| Checkpoint Replay (Ramesh, 2026) | Yes | Yes | None | $O(K - l)$ serial replay |
| Inverse Unlearning ($A_t^{-1}$) | Yes | No | None | Undefined at singular gates ($\det A_t = 0$) |
| Receipt Transport (Ramesh, 2026) | Pre-logged target | Matrix prod. | Per-token dense log | Dense log exceeds state size after 88 tokens |
| Unwrite (Qiao & Hu, 2026) | No (read-flagged) | Yes | Shadow batch row | Requires marking candidate spans at read time |
| **PME$(b, C)$** | **Yes** | **Yes (0 divisions)** | **Tree summary** | $O(b\log_b(K/C))$ single-layer exact; multi-layer forcing needs selective refresh |

Gated delta layers routinely produce singular or near-singular transitions to erase stale memory ($\alpha_t = 0 \Rightarrow \mathrm{rank}\,A_t = 0$, $\beta_t = 1 \Rightarrow \det A_t = 0$). On pretrained 24-layer `Gated-Deltanet-1.3B`, transitions hit $\min \alpha_t = 4.30 \times 10^{-16}$, $\min |1 - \beta_t| = 3.15 \times 10^{-4}$ ($\kappa_2(A_t) \le 3.17 \times 10^3$), and up to 11.44% of tokens in a layer satisfy $|1 - \beta_t| < 10^{-2}$.

## Mechanism

1. **Semidirect monoid without inverses.** Transitions live in $(\mathcal{M}, \circ, e)$:
   $$(A_2, B_2) \circ (A_1, B_1) = (A_2 A_1,\; A_2 B_1 + B_2), \qquad e = (1_R, 0_{\mathcal{S}}).$$
   No $A^{-1}$ or $-B$ is used. Storing transitions in a balanced $b$-ary segment tree lets us excise any span $[l, r]$ by replacing covered nodes with $e = (I, 0)$ and updating $O(\log_b(K/C))$ ancestors:
   ```text
              Root  F'_root = F'_3 o e o F'_1 o F_0       (0 divisions)
                   /           |       |          \
                 F_0         F'_1    F'_2 <- e    F'_3
               [1..4]     e o e o f6 o f5  [9..12]  f16 o f15 o f14 o e
                                          (skipped)
   ```
2. **Chunked leaves + unit-triangular WY.** For dense $d \times d$ heads, operators are stored only above $C$-token chunks while keeping the token tape $(\alpha_t, \beta_t, k_t, v_t)$. Split boundary chunks are rebuilt by forward substitution on a unit-lower-triangular system $L = I_m + \Gamma$ ($\det L = 1$, zero divisions even with $\alpha_i = 0$ and $\beta_j = 1$ in the same chunk). At $C = 64, b = 4$, per-token storage drops $25.1\times$ vs. $C = 1$.
3. **Mamba-3 trapezoidal boundary fix.** In Mamba-3 SISO's rotating complex frame ($\mathbb{C}^{N/2}$), trapezoidal discretization couples token $t$ to its predecessor $p(t) = t - 1$. Exact excision replaces $[l, r]$ with $e$ and updates the single post-gap token $r + 1$ so $p'(r + 1) = l - 1$. Skipping this 1-token update raises error on pretrained Mamba-3 1.5B from $2.24 \times 10^{-15}$ to $1.42 \times 10^{-3}$.

## Verification results

| Check | Scope | Result |
|---|---|---|
| Lean 4 (`Lean 4.36.0`) | 20 theorems (`AffineExcision.lean`) | `0 sorry`, `0` custom axioms, `0` warnings |
| Rational WY check (`fractions.Fraction`) | Simultaneous $\alpha = 0, \beta = 1$ over $\mathbb{Q}$ | Exact `0/1` diff on $A_{\mathrm{chunk}}, B_{\mathrm{chunk}}$ |
| Gated DeltaNet-1.3B (NVIDIA L4, 24L, BF16, $K=2{,}048$) | Worst layer/head error vs. `fp64` sequential oracle | $6.54 \times 10^{-15}$ (`fp64`), $5.14 \times 10^{-6}$ (`fp32`) |
| Mamba-3 SISO 1.5B (NVIDIA L4, 24L, BF16, $K=2{,}048$) | Worst layer/head error vs. official step reference | $2.24 \times 10^{-15}$ (`fp64`), $6.31 \times 10^{-6}$ (`complex64`); without boundary fix: $1.42 \times 10^{-3}$ |

Theorem 2 covers single-layer counterfactual recovery; multi-layer forcing residuals require selective suffix refresh (Section 4 of the paper).

## Files

- `PME_Shuravin_2026.pdf`: preprint PDF (10 pages).
- `AffineExcision.lean`: standalone Lean 4 proofs (zero external dependencies).
- `pme.py`: NumPy reference (`OperatorAlgebra`, `wy_chunk_operator`, `GatedDeltaAlgebra`, `Mamba3ComplexAlgebra`, `PMETree`).
- `tests/test_pme.py`: rational WY check, singular/subnormal/NaN excision, Mamba-3 boundary ablation, random-access leaf update, Table 1 and $2 \times 2$ trace.
- `receipts/pme_real_weights_receipts.json`: NVIDIA L4 validation logs for all 24 layers of both checkpoints.
- `pyproject.toml`: package metadata (`numpy>=1.24`).

## Usage

```bash
pip install -e .
```

Gated DeltaNet ($M_d(\mathbb{R})$):

```python
import numpy as np
from pme import GatedDeltaAlgebra, PMETree

T, d, dv = 4096, 32, 32
rng = np.random.default_rng(0)
alpha = rng.uniform(0.7, 0.99, T)
beta = rng.uniform(0.0, 2.0, T)
alpha[100] = 0.0   # rank-0 reset
beta[101] = 1.0    # rank-(d-1) erasure (det A = 0)
K = rng.normal(size=(T, d))
K /= np.linalg.norm(K, axis=1, keepdims=True)
V = rng.normal(size=(T, dv))

tree = PMETree(GatedDeltaAlgebra(alpha, beta, K, V), chunk_size=64, branching=4)
state_full = tree.state()
state_cf = tree.excise(100, 148)
```

Mamba-3 SISO ($\mathbb{C}^{N/2}$ with trapezoidal boundary re-binding):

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
state_cf = tree.excise(600, 640, boundary_fix=True)
```

## Running proofs and tests

```bash
lean AffineExcision.lean
python -m unittest discover -s tests -v
```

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

MIT. See `LICENSE`.
