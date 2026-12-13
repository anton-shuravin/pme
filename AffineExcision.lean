/-!
# Prefix-Monoid Excision (PME): Lean 4 Mechanization

Formal proofs accompanying:
  "Prefix-Monoid Excision: Division-Free Context Removal in Singular State Space Models"

Self-contained Lean 4 mechanization (zero external dependencies, zero `sorry`,
zero custom axioms) of:
  1. Division-free affine endomorphism monoid & left action homomorphism (Theorem 1)
  2. Prefix fold equivalence, single-token and contiguous-span excision (Theorem 2)
  3. Balanced 4-ary segment tree fold equivalence & direct path-only leaf excision
  4. Predecessor-coupled (Mamba-3 trapezoidal) 1-token boundary re-binding excision
  5. Universal 2x2 rank-collapse determinant identities & worked singular trace
-/

namespace AffineExcision

/--
Left linear action of an associative unital operator algebra `R` on an additive
state space `S`. Neither multiplicative inverses (`A⁻¹`) nor additive inverses (`-B`)
are assumed.
-/
structure LinearAction (R : Type u) (S : Type v) where
  mulR       : R → R → R
  oneR       : R
  addS       : S → S → S
  zeroS      : S
  actR       : R → S → S
  mulR_assoc : ∀ a b c, mulR (mulR a b) c = mulR a (mulR b c)
  oneR_mul   : ∀ a, mulR oneR a = a
  mul_oneR   : ∀ a, mulR a oneR = a
  addS_assoc : ∀ x y z, addS (addS x y) z = addS x (addS y z)
  zeroS_add  : ∀ x, addS zeroS x = x
  add_zeroS  : ∀ x, addS x zeroS = x
  actR_mul   : ∀ a b s, actR (mulR a b) s = actR a (actR b s)
  actR_one   : ∀ s, actR oneR s = s
  actR_add   : ∀ a x y, actR a (addS x y) = addS (actR a x) (actR a y)
  actR_zero  : ∀ a, actR a zeroS = zeroS

/-- Affine state update pair `s ↦ A • s + B`. -/
structure AffineEndo (R : Type u) (S : Type v) where
  A : R
  B : S
  deriving DecidableEq, Repr

/-- Two-sided identity operator `e = (1_R, 0_S)`. -/
def idEndo (L : LinearAction R S) : AffineEndo R S :=
  { A := L.oneR, B := L.zeroS }

/-- Division-free semidirect product `(A₂, B₂) ∘ (A₁, B₁) = (A₂ A₁, A₂ • B₁ + B₂)`. -/
def comp (L : LinearAction R S) (f₂ f₁ : AffineEndo R S) : AffineEndo R S :=
  { A := L.mulR f₂.A f₁.A
    B := L.addS (L.actR f₂.A f₁.B) f₂.B }

/-- Action of an affine operator on state `s ∈ S`. -/
def eval (L : LinearAction R S) (f : AffineEndo R S) (s : S) : S :=
  L.addS (L.actR f.A s) f.B

/-! ## Section 1: Monoid Laws and Action Homomorphism (Theorem 1) -/

theorem comp_assoc (L : LinearAction R S) (f₃ f₂ f₁ : AffineEndo R S) :
    comp L (comp L f₃ f₂) f₁ = comp L f₃ (comp L f₂ f₁) := by
  cases f₃ with | mk A₃ B₃ =>
  cases f₂ with | mk A₂ B₂ =>
  cases f₁ with | mk A₁ B₁ =>
  simp only [comp]
  rw [L.mulR_assoc, L.actR_mul, L.actR_add, L.addS_assoc]

theorem id_comp (L : LinearAction R S) (f : AffineEndo R S) :
    comp L (idEndo L) f = f := by
  cases f with | mk A B =>
  simp only [comp, idEndo]
  rw [L.oneR_mul, L.actR_one, L.add_zeroS]

theorem comp_id (L : LinearAction R S) (f : AffineEndo R S) :
    comp L f (idEndo L) = f := by
  cases f with | mk A B =>
  simp only [comp, idEndo]
  rw [L.mul_oneR, L.actR_zero, L.zeroS_add]

theorem id_idem (L : LinearAction R S) :
    comp L (idEndo L) (idEndo L) = idEndo L :=
  id_comp L (idEndo L)

theorem eval_id (L : LinearAction R S) (s : S) :
    eval L (idEndo L) s = s := by
  simp only [eval, idEndo]
  rw [L.actR_one, L.add_zeroS]

theorem eval_comp (L : LinearAction R S) (f₂ f₁ : AffineEndo R S) (s : S) :
    eval L (comp L f₂ f₁) s = eval L f₂ (eval L f₁ s) := by
  cases f₂ with | mk A₂ B₂ =>
  cases f₁ with | mk A₁ B₁ =>
  simp only [eval, comp]
  rw [L.actR_add, L.actR_mul, L.addS_assoc]

/-! ## Section 2: Prefix Fold Equivalence and Token/Span Excision (Theorem 2) -/

def runSeq (L : LinearAction R S) (fs : List (AffineEndo R S)) (s : S) : S :=
  match fs with
  | []      => s
  | f :: tl => runSeq L tl (eval L f s)

def foldMonoid (L : LinearAction R S) (fs : List (AffineEndo R S)) : AffineEndo R S :=
  match fs with
  | []      => idEndo L
  | f :: tl => comp L (foldMonoid L tl) f

theorem eval_foldMonoid_eq_runSeq (L : LinearAction R S)
    (fs : List (AffineEndo R S)) (s : S) :
    eval L (foldMonoid L fs) s = runSeq L fs s := by
  induction fs generalizing s with
  | nil =>
    simp only [foldMonoid, runSeq, eval_id]
  | cons f tl ih =>
    simp only [foldMonoid, runSeq]
    rw [eval_comp, ih]

theorem foldMonoid_append (L : LinearAction R S)
    (xs ys : List (AffineEndo R S)) :
    foldMonoid L (xs ++ ys) = comp L (foldMonoid L ys) (foldMonoid L xs) := by
  induction xs with
  | nil =>
    simp only [List.nil_append, foldMonoid, comp_id]
  | cons x tl ih =>
    simp only [List.cons_append, foldMonoid]
    rw [ih, comp_assoc]

theorem singular_excision_exact (L : LinearAction R S)
    (pre suf : List (AffineEndo R S)) (f_removed : AffineEndo R S) (s₀ : S) :
    let _ := f_removed
    eval L (foldMonoid L (pre ++ (idEndo L :: suf))) s₀ =
      runSeq L (pre ++ suf) s₀ := by
  rw [foldMonoid_append]
  simp only [foldMonoid]
  rw [comp_id, ← foldMonoid_append, eval_foldMonoid_eq_runSeq]

def repeatId (L : LinearAction R S) : Nat → List (AffineEndo R S)
  | 0     => []
  | n + 1 => idEndo L :: repeatId L n

theorem foldMonoid_repeatId (L : LinearAction R S) (n : Nat) :
    foldMonoid L (repeatId L n) = idEndo L := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [repeatId, foldMonoid]
    rw [ih, id_idem]

theorem span_excision_exact (L : LinearAction R S)
    (pre suf : List (AffineEndo R S)) (m : Nat) (s₀ : S) :
    eval L (foldMonoid L ((pre ++ repeatId L m) ++ suf)) s₀ =
      runSeq L (pre ++ suf) s₀ := by
  rw [foldMonoid_append, foldMonoid_append, foldMonoid_repeatId, id_comp,
      ← foldMonoid_append, eval_foldMonoid_eq_runSeq]

/-! ## Section 3: Balanced 4-ary Segment Tree & Direct Path-Only Excision -/

inductive Tree4 (α : Type u) where
  | leaf : α → Tree4 α
  | node : Tree4 α → Tree4 α → Tree4 α → Tree4 α → Tree4 α

def evalTree4 (L : LinearAction R S) : Tree4 (AffineEndo R S) → AffineEndo R S
  | .leaf f            => f
  | .node c₀ c₁ c₂ c₃ =>
      comp L (comp L (evalTree4 L c₃) (evalTree4 L c₂))
             (comp L (evalTree4 L c₁) (evalTree4 L c₀))

def flattenTree4 : Tree4 α → List α
  | .leaf x            => [x]
  | .node c₀ c₁ c₂ c₃ =>
      flattenTree4 c₀ ++ flattenTree4 c₁ ++ flattenTree4 c₂ ++ flattenTree4 c₃

theorem evalTree4_eq_foldMonoid (L : LinearAction R S)
    (t : Tree4 (AffineEndo R S)) :
    evalTree4 L t = foldMonoid L (flattenTree4 t) := by
  induction t with
  | leaf f =>
    simp only [evalTree4, flattenTree4, foldMonoid]
    rw [id_comp]
  | node c₀ c₁ c₂ c₃ ih₀ ih₁ ih₂ ih₃ =>
    simp only [evalTree4, flattenTree4]
    rw [foldMonoid_append, foldMonoid_append, foldMonoid_append]
    rw [ih₀, ih₁, ih₂, ih₃]
    rw [comp_assoc]

/-- Branch selector for a root-to-subtree path in a 4-ary PME tree. -/
inductive Branch4 where
  | c0 | c1 | c2 | c3
  deriving DecidableEq, Repr

/--
Direct path-only excision in `Tree4`: walks only the selected `path`, replacing
the target leaf or covered internal subtree with `.leaf (idEndo L)` while leaving
all sibling subtrees untouched (corresponding to `O(log_4 K)` ancestor updates).
-/
def excisePath4 (L : LinearAction R S) :
    List Branch4 → Tree4 (AffineEndo R S) → Tree4 (AffineEndo R S)
  | [], _ => .leaf (idEndo L)
  | _ :: _, .leaf f => .leaf f
  | .c0 :: rest, .node c₀ c₁ c₂ c₃ => .node (excisePath4 L rest c₀) c₁ c₂ c₃
  | .c1 :: rest, .node c₀ c₁ c₂ c₃ => .node c₀ (excisePath4 L rest c₁) c₂ c₃
  | .c2 :: rest, .node c₀ c₁ c₂ c₃ => .node c₀ c₁ (excisePath4 L rest c₂) c₃
  | .c3 :: rest, .node c₀ c₁ c₂ c₃ => .node c₀ c₁ c₂ (excisePath4 L rest c₃)

/-- Counterfactual flattened stream with the target leaf or subtree omitted. -/
def omitPath4 : List Branch4 → Tree4 α → List α
  | [], _ => []
  | _ :: _, .leaf x => [x]
  | .c0 :: rest, .node c₀ c₁ c₂ c₃ =>
      omitPath4 rest c₀ ++ flattenTree4 c₁ ++ flattenTree4 c₂ ++ flattenTree4 c₃
  | .c1 :: rest, .node c₀ c₁ c₂ c₃ =>
      flattenTree4 c₀ ++ omitPath4 rest c₁ ++ flattenTree4 c₂ ++ flattenTree4 c₃
  | .c2 :: rest, .node c₀ c₁ c₂ c₃ =>
      flattenTree4 c₀ ++ flattenTree4 c₁ ++ omitPath4 rest c₂ ++ flattenTree4 c₃
  | .c3 :: rest, .node c₀ c₁ c₂ c₃ =>
      flattenTree4 c₀ ++ flattenTree4 c₁ ++ flattenTree4 c₂ ++ omitPath4 rest c₃

theorem evalTree4_excisePath4 (L : LinearAction R S)
    (path : List Branch4) (t : Tree4 (AffineEndo R S)) :
    evalTree4 L (excisePath4 L path t) = foldMonoid L (omitPath4 path t) := by
  induction path generalizing t with
  | nil =>
    simp only [excisePath4, omitPath4, evalTree4, foldMonoid]
  | cons b rest ih =>
    cases t with
    | leaf f =>
      simp only [excisePath4, omitPath4, evalTree4, foldMonoid]
      rw [id_comp]
    | node c₀ c₁ c₂ c₃ =>
      cases b <;>
        simp only [excisePath4, omitPath4, evalTree4] <;>
        rw [foldMonoid_append, foldMonoid_append, foldMonoid_append] <;>
        simp only [ih, evalTree4_eq_foldMonoid] <;>
        rw [comp_assoc]

/--
Path-only `Tree4` excision theorem: neutralizing any single leaf or maximal
covered internal subtree along `path` yields the exact counterfactual state of
running the sequence with that leaf/subtree never stored.
-/
theorem tree4_excise_path_exact (L : LinearAction R S)
    (path : List Branch4) (t : Tree4 (AffineEndo R S)) (s₀ : S) :
    eval L (evalTree4 L (excisePath4 L path t)) s₀ =
      runSeq L (omitPath4 path t) s₀ := by
  rw [evalTree4_excisePath4, eval_foldMonoid_eq_runSeq]

/-! ## Section 3b: Predecessor-Coupled (Mamba-3 Trapezoidal) Boundary Excision -/

/--
Compile a token stream `xs` into affine operators where each step `t` depends on
both the current token `x_t` and its immediate predecessor `prev = x_{t-1}`
(modeling Mamba-3's trapezoidal discretization in the rotating complex frame).
-/
def trapOps (mkOp : Option X → X → AffineEndo R S) (prev : Option X) :
    List X → List (AffineEndo R S)
  | []      => []
  | x :: xs => mkOp prev x :: trapOps mkOp (some x) xs

/-- Immediate predecessor produced at the end of a token list. -/
def lastOpt (prev : Option X) : List X → Option X
  | []      => prev
  | x :: xs => lastOpt (some x) xs

theorem trapOps_append (mkOp : Option X → X → AffineEndo R S)
    (prev : Option X) (xs ys : List X) :
    trapOps mkOp prev (xs ++ ys) =
      trapOps mkOp prev xs ++ trapOps mkOp (lastOpt prev xs) ys := by
  induction xs generalizing prev with
  | nil => rfl
  | cons x tl ih =>
    simp only [List.cons_append, trapOps, lastOpt]
    rw [ih]

/--
Exact Mamba-3 trapezoidal excision with 1-token boundary re-binding:
excising an arbitrary span `span` from `pre ++ span ++ (x_next :: suf)` requires
neutralizing `span` to `repeatId L span.length` AND updating only the single
post-gap token `x_next` so its predecessor is `lastOpt prev pre` (`l - 1`)
rather than `lastOpt prev (pre ++ span)` (`r`). All other operators in `pre`
and `suf` remain untouched.
-/
theorem trapezoid_excision_exact (L : LinearAction R S)
    (mkOp : Option X → X → AffineEndo R S) (prev : Option X)
    (pre span : List X) (x_next : X) (suf : List X) (s₀ : S) :
    let ops_pre  := trapOps mkOp prev pre
    let op_next' := mkOp (lastOpt prev pre) x_next
    let ops_suf  := trapOps mkOp (some x_next) suf
    eval L (foldMonoid L ((ops_pre ++ repeatId L span.length) ++ (op_next' :: ops_suf))) s₀ =
      runSeq L (trapOps mkOp prev (pre ++ (x_next :: suf))) s₀ := by
  dsimp only
  rw [span_excision_exact, trapOps_append]
  rfl

/-! ## Section 4: Rank-Collapse Identities & Worked 2x2 Singular Trace -/

structure Mat2Int where
  a11 : Int
  a12 : Int
  a21 : Int
  a22 : Int
  deriving DecidableEq, Repr

structure Vec2Int where
  x : Int
  y : Int
  deriving DecidableEq, Repr

def det2 (M : Mat2Int) : Int :=
  M.a11 * M.a22 - M.a12 * M.a21

def mat2Mul (M N : Mat2Int) : Mat2Int :=
  { a11 := M.a11 * N.a11 + M.a12 * N.a21
    a12 := M.a11 * N.a12 + M.a12 * N.a22
    a21 := M.a21 * N.a11 + M.a22 * N.a21
    a22 := M.a21 * N.a12 + M.a22 * N.a22 }

def mat2Id : Mat2Int :=
  { a11 := 1, a12 := 0, a21 := 0, a22 := 1 }

def mat2Act (M : Mat2Int) (v : Vec2Int) : Vec2Int :=
  { x := M.a11 * v.x + M.a12 * v.y
    y := M.a21 * v.x + M.a22 * v.y }

def vec2Add (u v : Vec2Int) : Vec2Int :=
  { x := u.x + v.x, y := u.y + v.y }

def vec2Zero : Vec2Int :=
  { x := 0, y := 0 }

def compMat2 (f₂ f₁ : AffineEndo Mat2Int Vec2Int) : AffineEndo Mat2Int Vec2Int :=
  { A := mat2Mul f₂.A f₁.A
    B := vec2Add (mat2Act f₂.A f₁.B) f₂.B }

def evalMat2 (f : AffineEndo Mat2Int Vec2Int) (s : Vec2Int) : Vec2Int :=
  vec2Add (mat2Act f.A s) f.B

/--
Integer-scaled Gated DeltaNet transition `A = α · (‖k‖² I - β · k kᵀ)` in 2D
(avoids rational division: for normalized `k`, dividing by `‖k‖²` recovers
`α (I - β k kᵀ)`).
-/
def deltaMat2 (α β k1 k2 : Int) : Mat2Int :=
  let n2 := k1 * k1 + k2 * k2
  { a11 := α * (n2 - β * k1 * k1)
    a12 := -(α * β * k1 * k2)
    a21 := -(α * β * k2 * k1)
    a22 := α * (n2 - β * k2 * k2) }

/-- Proposition 1 (2D universal witness): hard forget-gate reset `α = 0` gives `det A = 0`. -/
theorem deltaMat2_hard_reset_singular (β k1 k2 : Int) :
    det2 (deltaMat2 0 β k1 k2) = 0 := by
  simp [det2, deltaMat2]

/-- Proposition 1 (2D universal witness): exact delta erasure `β = 1` gives `det A = 0` for all `α, k`. -/
theorem deltaMat2_erase_singular (α k1 k2 : Int) :
    det2 (deltaMat2 α 1 k1 k2) = 0 := by
  simp only [det2, deltaMat2, Int.one_mul, Int.mul_one]
  have h1 : k1 * k1 + k2 * k2 - k1 * k1 = k2 * k2 := by omega
  have h2 : k1 * k1 + k2 * k2 - k2 * k2 = k1 * k1 := by omega
  rw [h1, h2]
  have hmul : (α * (k2 * k2)) * (α * (k1 * k1)) = (-(α * k1 * k2)) * (-(α * k2 * k1)) := by
    rw [Int.neg_mul_neg]
    calc
      α * (k2 * k2) * (α * (k1 * k1))
          = α * α * (k1 * k1 * (k2 * k2)) := by
              ac_rfl
      _   = α * k1 * k2 * (α * k2 * k1) := by
              ac_rfl
  rw [hmul, Int.sub_self]

def s0_trace : Vec2Int := { x := 10, y := 20 }

def f1_trace : AffineEndo Mat2Int Vec2Int :=
  { A := { a11 := 2, a12 := 0, a21 := 0, a22 := 1 }
    B := { x := 1, y := 2 } }

def f2_singular : AffineEndo Mat2Int Vec2Int :=
  { A := { a11 := 1, a12 := 0, a21 := 0, a22 := 0 }
    B := { x := 99, y := 77 } }

def f3_trace : AffineEndo Mat2Int Vec2Int :=
  { A := { a11 := 1, a12 := 1, a21 := 0, a22 := 3 }
    B := { x := 4, y := 5 } }

def idMat2 : AffineEndo Mat2Int Vec2Int :=
  { A := mat2Id, B := vec2Zero }

theorem f2_is_singular : det2 f2_singular.A = 0 := rfl

theorem worked_trace_excision_exact :
    evalMat2 (compMat2 f3_trace (compMat2 idMat2 f1_trace)) s0_trace =
      { x := 47, y := 71 } ∧
    evalMat2 (compMat2 f3_trace (compMat2 idMat2 f1_trace)) s0_trace =
      evalMat2 f3_trace (evalMat2 f1_trace s0_trace) :=
  ⟨rfl, rfl⟩

end AffineExcision
