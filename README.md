# Prefix-Monoid Excision (PME)

Reference implementation and formal Lean 4 mechanization for **Prefix-Monoid Excision: Division-Free Context Removal in Singular State Space Models** (Anton Shuravin, 2026).

PME maintains affine SSM transitions $S_t = A_t S_{t-1} + B_t$ inside a balanced $b$-ary segment tree over a division-free semidirect monoid $(R \times \mathcal{S}, \circ, e)$ so arbitrary spans $[l, r]$ can be excised retroactively in $O(b\log_b(K/C))$ monoid products with zero matrix inversions, including at rank-deficient gates ($\det A_t = 0$).

## Files

- `AffineExcision.lean` — standalone Lean 4 mechanization (20 theorems, zero external dependencies, `0 sorry`, `0` custom axioms).
- `pme.py` — NumPy reference implementation (`PMETree`, `GatedDeltaAlgebra` with unit-triangular WY chunk rebuild, `Mamba3ComplexAlgebra` with 1-token trapezoidal boundary re-binding).
- `tests/test_pme.py` — exact rational (`fractions.Fraction`) WY check under $\alpha = 0, \beta = 1$, singular/subnormal/NaN-excision tests, Mamba-3 boundary ablation, and $2\times 2$ trace.
- `receipts/pme_real_weights_receipts.json` — raw NVIDIA L4 verification receipt across all 24 layers of pretrained Gated DeltaNet-1.3B and Mamba-3-1.5B.

## Usage

```bash
pip install -e .
```

```python
import numpy as np
from pme import GatedDeltaAlgebra, PMETree

T, d, dv = 4096, 32, 32
rng = np.random.default_rng(0)
alpha = rng.uniform(0.7, 0.99, T)
beta = rng.uniform(0.0, 2.0, T)
alpha[100] = 0.0   # rank-0 hard forget reset
beta[101] = 1.0    # rank-(d-1) exact delta erasure
K = rng.normal(size=(T, d))
K /= np.linalg.norm(K, axis=1, keepdims=True)
V = rng.normal(size=(T, dv))

tree = PMETree(GatedDeltaAlgebra(alpha, beta, K, V), chunk_size=64, branching=4)
state_cf = tree.excise(100, 148)  # 9 monoid products, 0 divisions
```

## Verification

```bash
lean AffineExcision.lean
python -m unittest discover -s tests -v
```

| Verification | Result |
|---|---|
| Lean 4 (`Lean 4.36.0`) | 20 theorems verified (`0 sorry`, `0` custom axioms) |
| Unit-triangular WY over $\mathbb{Q}$ ($\alpha = 0, \beta = 1$) | Exact `0/1` diff on $A_{\mathrm{chunk}}, B_{\mathrm{chunk}}$ |
| Gated DeltaNet-1.3B (24L, BF16, NVIDIA L4, $K=2{,}048$) | Max single-layer error $6.54\times 10^{-15}$ (`fp64`) / $5.14\times 10^{-6}$ (`fp32`) |
| Mamba-3 SISO 1.5B (24L, BF16, NVIDIA L4, $K=2{,}048$) | Max single-layer error $2.24\times 10^{-15}$ (`fp64`) / $6.31\times 10^{-6}$ (`complex64`); without boundary fix: $1.42\times 10^{-3}$ |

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

MIT
