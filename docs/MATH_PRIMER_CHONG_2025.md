# A 2nd-Year Math & Systems Primer for Chong (2025) Grassmann Flows
*Written in the Spirit of Gilbert Strang and 3Blue1Brown*

---

## The Big Picture: Why Sequence Models Dream of Geometry

Imagine you are sitting in a lecture taking notes. Every time the professor speaks a sentence, what do you do? 
You do not transcribe every single syllable and keep hundreds of loose pages spread out across your desk. If you did, answering a question on page 50 would require you to constantly shuffle through all 49 prior pages. 

Yet, that is precisely how modern Transformers operate. In linear algebra terms, during autoregressive text generation, every token computes an attention score against all past tokens:

$$
\text{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{Q K^\top}{\sqrt{d}}\right)V
$$

To generate token $L$, the GPU must read all $L-1$ previous Key and Value vectors from memory. This **Key-Value (KV) cache** grows linearly $\mathcal{O}(L)$. During long-context autoregressive decoding (especially at small batch sizes across 32k or 128k context windows), while prefill remains compute-intensive, decoding stalls because the memory bus is choked transporting gigabytes of cached vectors from High Bandwidth Memory (HBM) into the processor cores.

This memory wall sparks a fascinating question: **Can we represent the past not as an ever-growing pile of individual vectors, but as an evolving geometric space?**

In 2025, Zhang Chong introduced **Grassmann Flows** (*GrassmannLM*). It proposed a radical departure from standard vector embeddings: represent token context as continuous **2-dimensional linear subspaces** living on a curved geometric manifold called the **Grassmannian**.

When we tried applying Chong's Plücker-coordinate approach beyond toy benchmarks, two distinct walls appeared immediately:
1. **Dimensionality & Feature Loss:** Compressing $d$-dimensional token embeddings down to $r$ dimensions and then collapsing token pairs into an L2-normalized 2D Plücker wedge ($z_t \wedge z_{t-\Delta}$) discards vector magnitude, limits each layer to fixed local offsets $\mathcal{W} \le 16$, and breaks closure under linear recurrent averaging.
2. **Single-Operator Floating-Point Instability:** Near-collinear tokens drive parallelogram areas toward zero, amplifying single-operator normalization gradients as $\mathcal{O}(1/\theta)$ in `FP32` (capped at $\mathcal{O}(1/\epsilon)$ once the clamp engages) and quantizing $v = u$ identically in `BF16`/`FP16` at $\theta \le 10^{-4}$ (though our full local `ChongGrassmannLM` reimplementation still trains stably without `NaN` crashes).

This primer walks through the linear algebra, the visual geometry, the systems architecture, and those exact failure modes when the theory met real-world hardware and applications.

---

## Act 1: The Grassmannian & Plücker Coordinates (Column Spaces and Shadow Areas)

### 1. What is a 2D Subspace?
Let's start with sophomore linear algebra. Suppose you have two vectors $u$ and $v$ in an $r$-dimensional vector space $\mathbb{R}^r$ (for instance, $r = 8$ or $r = 32$). 
As long as $u$ and $v$ do not point along the exact same line, their linear combinations:

$$
\mathcal{V} = \mathrm{span}\{u, v\} = \{\alpha u + \beta v \mid \alpha, \beta \in \mathbb{R}\}
$$

form a **flat 2-dimensional plane passing through the origin $(0,0,\dots,0)$**. 

Chong's core intuition was linguistic:
* A single token $x_t$ is a 1D vector.
* But language is about *relations*. Two interacting tokens (for instance, the adjective `"quantum"` and the noun `"computing"`) span a 2D concept plane $\mathrm{span}\{z_t, z_{t-\Delta}\}$.
* Instead of saving both vectors, what if we just store the **plane** they span?

### 2. The Basis Equivalence Problem
How do you store a plane in computer memory? 
The obvious way is to build an $r \times 2$ matrix $U = [u \mid v]$ whose columns are the basis vectors. But there is an immediate mathematical roadblock: **the choice of basis is arbitrary**. 

If you take your two basis vectors and rotate them by $45^\circ$ inside that plane, or scale them, the matrix $U$ changes completely, but the physical plane itself has not moved an inch! Formally:

$$
\mathrm{col}(U) = \mathrm{col}(U R) \quad \text{for any invertible } 2 \times 2 \text{ matrix } R \in \mathrm{GL}(2)
$$

If you feed $U$ into a neural network, the network will see different numbers for the exact same underlying concept. 

To study the set of planes themselves, mathematicians defined the **Grassmannian manifold**, denoted $\mathrm{Gr}(k, r)$:
> **Definition:** The Grassmannian $\mathrm{Gr}(k, r)$ is the set of all $k$-dimensional linear subspaces of an $r$-dimensional vector space $\mathbb{R}^r$.

For 2D planes ($k = 2$) in an 8-dimensional space ($r = 8$), the dimension of this curved geometric space is:

$$
\dim \mathrm{Gr}(k, r) = k(r - k) = 2 \times (8 - 2) = 12
$$

Notice why: an $8 \times 2$ basis matrix holds $16$ entries, minus the $2 \times 2 = 4$ degrees of freedom from invertible basis changes $R \in \mathrm{GL}(2)$, leaving $12$ intrinsic dimensions.

### 3. Plücker Coordinates: The Shadow of a Parallelogram
How do we give a 2D plane a coordinate vector that is completely independent of the basis we picked? 

Think of 3-dimensional multivariable calculus. How do you find the area of the parallelogram spanned by two vectors $\vec{u}$ and $\vec{v}$ in $\mathbb{R}^3$? You take their **cross product** $\vec{u} \times \vec{v}$:

$$
\vec{u} \times \vec{v} = (u_2 v_3 - u_3 v_2) \, \mathbf{i} + (u_3 v_1 - u_1 v_3) \, \mathbf{j} + (u_1 v_2 - u_2 v_1) \, \mathbf{k}
$$

The components of the cross product are just $2 \times 2$ determinants! Each component represents the **signed area of the shadow** that the parallelogram casts onto the coordinate planes $(y, z)$, $(z, x)$, and $(x, y)$.

In higher dimensions ($r > 3$), there is no single perpendicular normal vector. But the shadows remain! 
This generalization is the **exterior wedge product** $u \wedge v$. For every pair of coordinate axes $1 \le i < j \le r$, we compute the $2 \times 2$ minor determinant:

$$
p_{ij} = u_i v_j - u_j v_i
$$

* **Geometric Meaning:** $p_{ij}$ is the signed area of the projected 2D parallelogram onto the 2D coordinate plane formed by axes $i$ and $j$.
* **Total Coordinate Count:** The number of independent pairs is:

$$
\binom{r}{2} = \frac{r(r - 1)}{2}
$$

  For $r = 8$, there are $\binom{8}{2} = 28$ Plücker coordinates. For Chong's baseline with $r = 32$, there are $\binom{32}{2} = 496$ coordinates.

If you change the basis from $[u \mid v]$ to $[u \mid v] R$, every single $p_{ij}$ is simply multiplied by the scalar determinant $\det(R)$, so its projective equivalence class uniquely identifies the unoriented plane. Unit-normalizing $\hat{p} = p / \Vert p \Vert_2$ removes the magnitude ambiguity $|\det(R)|$, leaving only a sign ambiguity $\hat{p} \sim -\hat{p}$ corresponding to orientation reversal ($\det(R) < 0$). We have embedded the Grassmannian $\mathrm{Gr}(2, r)$ into projective space:

$$
\iota: \mathrm{Gr}(2, r) \hookrightarrow \mathbb{P}^{\binom{r}{2}-1}
$$

### 4. The Quadratic Grassmann-Plücker Relations
Here is the catch: You cannot just write down 496 random numbers and claim they form a 2D plane. 
A **nonzero** vector of Plücker coordinates represents a genuine 2D plane if and only if it satisfies a set of quadratic equations called the **Grassmann-Plücker relations**:

$$
\forall \, i < j < k < \ell: \quad p_{ij} p_{k\ell} - p_{ik} p_{j\ell} + p_{i\ell} p_{jk} = 0
$$

If these equations do not equal zero, the vector is still a valid **bivector** in the ambient exterior algebra $\bigwedge^2 \mathbb{R}^r$, but it is **non-decomposable**—it cannot be written as $u \wedge v$ for any pair of vectors, and therefore represents **no single 2D plane**. Keep this fact in mind—it returns in Act 3.

---

## Act 2: The Architecture of Chong's `ChongGrassmannLayer`

Let's look at how Chong turned this differential geometry into a deep learning layer. 

```
[Hidden State H_t] ---> W_red ---> Bottleneck Vector z_t (r = 32)
                                          |
    +-------------------------------------+-------------------------------------+
    |                  Multi-Scale Temporal Lags (Δ ∈ {1, 2, 4, 8, 12, 16})       |
    v                                                                           v
Pair (z_t, z_{t-1})                                                   Pair (z_t, z_{t-16})
    |                                                                           |
Wedge Product (u ∧ v)                                                 Wedge Product (u ∧ v)
    |                                                                           |
Norm Clamp [p / ||p||]                                                Norm Clamp [p / ||p||]
    +-------------------------------------+-------------------------------------+
                                          |
                                          v
                         Linear Scale Average: p_avg = (1/6) Σ p^(Δ)
                                          |
                                          v
                         W_plu Projection: g_t ∈ R^{d_model}
                                          |
                         Gated Residual + Post-LN FFN: H_mix = LN(Gate ⊙ H_t + (1 - Gate) ⊙ g_t) -> LN(H_mix + FFN(H_mix))
```

### The Step-by-Step Mechanism
1. **Dimensionality Reduction:** The hidden state $H_t \in \mathbb{R}^{256}$ is projected down to a compact bottleneck dimension $r = 32$ and $L_2$-normalized along the feature axis (`dim=-1`, PyTorch default `eps=1e-12`):

$$
z_t = \mathrm{normalize}(W_{\text{red}} H_t, \, p=2, \, \text{dim}=-1) \in \mathbb{R}^{32}
$$

2. **Multi-Scale Discrete Windows:** To capture both immediate grammar and broader context, Chong defines six discrete temporal offsets:

$$
\mathcal{W} = \{1, 2, 4, 8, 12, 16\}
$$

3. **Plücker Wedge Accumulation:** For each temporal offset $\Delta \in \mathcal{W}$, the layer retrieves the past token $z_{t-\Delta}$ (zero-padded for causal boundaries $t - \Delta < 0$) and computes the 496 Plücker coordinates:

$$
p^{(\Delta)}_{ij} = z_{t, i} z_{t-\Delta, j} - z_{t, j} z_{t-\Delta, i}
$$

4. **Area Normalization:** The coordinate vector is normalized by its Euclidean length (the parallelogram area), protected by an epsilon clamp (`1e-6` in `ChongGrassmannLayer`):

$$
\hat{p}^{(\Delta)} = \frac{p^{(\Delta)}}{\max\left(\Vert p^{(\Delta)}\Vert_2, \, 10^{-6}\right)}
$$

5. **Scale Averaging & Gated Mixing:** The normalized coordinates are averaged across all six offsets (fixed denominator `6`, producing an ambient 496-D feature vector rather than a Grassmannian point):

$$
p_{\text{avg}} = \frac{1}{6} \sum_{\Delta \in \mathcal{W}} \hat{p}^{(\Delta)}
$$

   Finally, $p_{\text{avg}}$ is projected back to dimension $d_{\text{model}} = 256$ via $W_{\text{plu}}$ (with dropout), blended with $H_t$ through a learned sigmoid gate and `LayerNorm` (`ln_mix`), and passed through a Post-LN feed-forward block (`ln_ffn(H_mix + FFN(H_mix))`).

It is an elegant formulation on paper. In our controlled Wikitext-2 evaluation, Chong's local layer trains stably without crashing, but trails both `SpectralGrassmannLM` and `TransformerLM` in perplexity while incurring higher memory-bandwidth cost and resisting long-range recurrent extension. Why?

---

## Act 3: The Design-Space Autopsy — Three Hazards When Stabilizing & Extending Subspace Layers

An engineering audit reveals three structural design-space hazards when analyzing Chong's operator and attempting to extend subspace representations into a long-range recurrent architecture (note that our own `FP32` and `BF16` reimplementations of `ChongGrassmannLM` train stably without `NaN` crashes, so Hazard 1 is isolated at the single-operator level, Hazard 2 arises when pivoting to naive symmetric outer-product accumulators, and Hazard 3 blocks manifold-preserving linear recurrence):

---

### Hazard 1: Collinearity Gradient Amplification (The Parallelogram Hazard)
* **The Geometry:** What is the Euclidean norm of a Plücker coordinate vector? 
  By the classical Lagrange identity for exterior algebra, the length of the wedge product equals the geometric area of the 2D parallelogram:

$$
\Vert u \wedge v\Vert_2 = \Vert u\Vert_2 \Vert v\Vert_2 \sin \theta
$$

  where $\theta$ is the angle between the two token vectors.

* **The Linguistic Collision:** In natural language, tokens that appear right next to each other are often semantically correlated (e.g., compound nouns, phrases like `"Los Angeles"`, or repeated tokens). In representation space, their vectors point almost in the exact same direction ($\cos \theta \to 1.0$). 

* **The Geometric Collapse:** As the angle $\theta \to 0$, the parallelogram flattens into a needle. Its area collapses toward zero:

$$
\lim_{\theta \to 0} \Vert u \wedge v\Vert_2 = 0
$$

* **The Gradient Shock:** 
  To prevent dividing by zero on the forward pass, Chong added an epsilon clamp: $\max(\text{area}, 10^{-6})$. 
  The forward pass does not crash. But look at what happens during **backpropagation**!

  Using multivariable calculus, let's take the derivative of normalizing any vector $y = x / \Vert x\Vert$:

$$
\frac{\partial}{\partial x} \left(\frac{x}{\Vert x\Vert}\right) = \frac{I - \hat{x}\hat{x}^\top}{\Vert x\Vert}
$$

  Notice that the denominator contains $\Vert x\Vert$—the area!
  
  When two unit token vectors are nearly collinear, the area $\Vert u \wedge v \Vert_2 = |\sin\theta|$ is tiny ($\sim 10^{-5}$). By the chain rule ($D_u \hat{p} = D_p \hat{p} \circ D_u p$), the worst-case operator norm of the composed Jacobian along orientation-changing directions scales as:

$$
\left\Vert D_u \hat{p} \right\Vert_2 \sim \frac{1}{\Vert u \wedge v\Vert_2} = \frac{1}{|\sin\theta|} \to \infty
$$

  This characterizes worst-case local sensitivity (not necessarily every downstream loss). In single-operator stress tests (`eps_clamp = 1e-5`, vs. `1e-6` in `ChongGrassmannLayer`), probe gradients grow as $\mathcal{O}(1/\theta)$ until either `BF16`/`FP16` quantizes $v = u$ identically under the tested perturbation construction (starting at $\theta \le 10^{-4}$) or the `FP32` clamp engages ($\theta = 10^{-6}$). Note that below $\epsilon$, clamping freezes the denominator ($f_\epsilon(p) = p / \epsilon$, Jacobian $I/\epsilon$), which **caps** gradient amplification at $\mathcal{O}(1/\epsilon)$ rather than eliminating it.

---

### Hazard 2: The Commutative Trap in Naive Symmetric Extensions (Not a Bug in Chong's Wedge)
* **Important Distinction:** Chong's pairwise exterior wedge product $u \wedge v = -(v \wedge u)$ is **antisymmetric** (swapping two tokens flips the sign, and Chong's model also uses learned positional embeddings). Hazard 2 is **not** a bug in Chong's original layer—it is the trap you fall into if you leave Plücker wedges behind and naively switch to symmetric outer-product sums $\sum_t z_t z_t^\top$.
* **The Algebra:** In linear algebra, outer products are symmetric, and addition is commutative:

$$
A + B = B + A
$$

* **The Failure:** Suppose we accumulate context by adding outer products $z_t z_t^\top$. 
  Consider the two phrases:

$$
\text{Phrase A: "dog bites man"}
$$

$$
\text{Phrase B: "man bites dog"}
$$

  In naive outer-product space:

$$
S_{\text{A}} = z_{\text{dog}} z_{\text{dog}}^\top + z_{\text{bites}} z_{\text{bites}}^\top + z_{\text{man}} z_{\text{man}}^\top
$$

$$
S_{\text{B}} = z_{\text{man}} z_{\text{man}}^\top + z_{\text{bites}} z_{\text{bites}}^\top + z_{\text{dog}} z_{\text{dog}}^\top
$$

  Because addition is commutative, $S_{\text{A}} = S_{\text{B}}$! The matrix is completely blind to word order.

* **What about the wedge product?**
  The wedge product is alternating (antisymmetric): $u \wedge v = -(v \wedge u)$. 
  While this introduces a negative sign, downstream layers that compute norms $\Vert u \wedge v\Vert^2$ or symmetric quadratic forms discard this sign. In unweighted local symmetric covariance accumulators, distinct lag-dependent orthogonal transformations provide one norm-preserving mechanism for breaking intrinsic permutation invariance.

---

### Hazard 3: Tunneling Off the Manifold (Non-Closure Under Linear Aggregation)
* **The Geometry:** The Grassmannian $\mathrm{Gr}(2, r)$ is a **curved manifold**, not a flat vector space.
* **The Earth-Tunneling Analogy:** 
  Think of the surface of the Earth. A point on the equator and a point on the North Pole both lie on the sphere. But what happens if you take their standard 3D linear average? 
  The midpoint $\frac{1}{2}(x_1 + x_2)$ is buried deep inside the Earth's mantle! It has completely left the surface of the sphere.

* **The Failure in Chong's Layer:**
  In step 5 of `ChongGrassmannLayer`, the model takes a linear average of the coordinates across six different window offsets:

$$
p_{\text{avg}} = \frac{1}{6} \left( \hat{p}^{(1)} + \hat{p}^{(2)} + \hat{p}^{(4)} + \hat{p}^{(8)} + \hat{p}^{(12)} + \hat{p}^{(16)} \right)
$$

  When you add Plücker coordinate vectors, the sum almost **never satisfies the quadratic Grassmann-Plücker relations**:

$$
p_{ij} p_{k\ell} - p_{ik} p_{j\ell} + p_{i\ell} p_{jk} \neq 0
$$

  Geometrically, $p_{\text{avg}}$ tunnels off the Grassmannian into the ambient exterior-power vector space $\bigwedge^2 \mathbb{R}^r$, ceasing to represent a single valid 2D plane. Inside Chong's local layer, using $p_{\text{avg}}$ solely as an ambient 496-D feature vector feeding $W_{\text{plu}}$ is benign. Non-closure becomes a structural constraint specifically when attempting to extend Plücker coordinates into a long-range recurrent EMA state that remains on the Grassmannian: while ordinary vector addition is associative in the ambient space, projecting the state back onto $\mathrm{Gr}(2, r)$ at every step destroys the simple affine recurrence structure used by standard $\mathcal{O}(\log L)$ associative parallel scans.

---

## Act 4: The Empirical Reality Check (Wikitext-2, Precision Stress & GPU Telemetry)

To test whether these geometric and numerical tradeoffs matter in practice, `ChongGrassmannLM` was evaluated against a standard causal `TransformerLM`, `GatedLinearAttentionLM`, and `SpectralGrassmannLM` under matched hyperparameter tuning (`wikitext_tune`), multi-seed runs (`wikitext_multiseed_clean`), precision stress tests (`collinearity_precision_stress`), and non-spilling GPU profiling (`systems_decode_clean`):

### 1. Matched 12-Epoch Wikitext-2 Tuning & 3-Seed Evaluation ($B=32$, `LR=2e-3`, Wired Dropout, Seeds 42, 1337, 2026)
Following an initial `3e-4..1e-3` exploration (`wikitext_tune.json`) and a dropout-wiring fix, `ChongGrassmannLM` and `TransformerLM` were swept over `{1e-3, 2e-3} × {0.1, 0.2}` and `SpectralGrassmannLM` was evaluated at `(1e-3, 0.2)` and `(2e-3, 0.2)` with active dropout verified (`patch_c2_dropout_lr.json`). Table 1 compares all three core models across 3 seeds at the shared `lr=2e-3` setting (`TransformerLM`'s bracketed optimum, with `d=0.1` for Chong/Transformer and `d=0.2` for Spectral), while Chong and Spectral continued improving up to `4e-3`:

| Architecture | Best Val PPL (Mean $\pm$ Std) | Held-Out Test PPL (Mean $\pm$ Std) | Status / Diagnostic |
| :--- | :---: | :---: | :--- |
| **ChongGrassmannLM (2025 Reimpl.)** | $314.25 \pm 1.90$ | $322.00 \pm 0.50$ | Trains stably (`BF16 s=42` at `1e-3`: `464.21` / `473.68`, no divergence), but trails Spectral and Transformer. |
| **SpectralGrassmannLM (Ours)** | $264.43 \pm 4.41$ | $276.50 \pm 3.91$ | Convex PSD relaxation + Spectral Filtering (`-49.82` Val / `-45.50` Test PPL vs. Chong; flat `18.0 KiB` state). |
| **Standard TransformerLM (Post-LN)** | **$238.25 \pm 0.76$** | **$246.05 \pm 1.83$** | Quadratic $\mathcal{O}(L^2)$ self-attention (`-76.00` Val / `-75.95` Test PPL vs. Chong; $\mathcal{O}(L)$ KV-cache). |

* **Upper-LR Stability Bracket (Single-Seed Exploratory, `s=42`, `LR ∈ {3e-3, 4e-3}`):** Distinct from the 3-seed controlled `2e-3` table above, Post-LN `TransformerLM` collapses above `2e-3` (`756.40` Val at `3e-3`, `1,384.58` Val at `4e-3`), whereas **both** attention-free models remain stable (`ChongGrassmannLM` flattens at `289.35 / 295.87` at `4e-3`; `SpectralGrassmannLM` reaches **`226.72` Val / `235.12` Test** at `4e-3`). High-LR survival therefore reflects attention-free layers vs. Post-LN attention (a Pre-LN Transformer may remain stable higher), not uniquely Tikhonov or Cayley stabilization.

### 2. Mixed-Precision (`FP32` / `BF16` / `FP16`) Collinearity Stress & GPU Telemetry
* **Collinearity Condition Number & Quantization (`collinearity_precision_stress`):** As two tokens approach collinearity ($\theta \to 10^{-6}\text{ rad}$), the analytic/`FP64` Gram condition number grows to $\kappa_{\text{sub}}(G) = 4.00 \times 10^{12}$. With `eps_clamp = 1e-5`, Chong's `FP32` wedge backward gradient norm spikes to **`56,172.90`** at $\theta = 10^{-6}$, while in `BF16` and `FP16` the tokens quantize to $v = u$ at $\theta \le 10^{-4}$ (zeroing the Plücker signal before normalization). In contrast, Tikhonov $P_\gamma(S)$ (via `FP32` Gram solve) bounds $\kappa_{\text{sub}}(G + \gamma I) \le 5.0$ at $\gamma=0.5$ (`0.2056–0.2060` gradient norm across `FP32`/`BF16`/`FP16`) and $\le 101.0$ at $\gamma=0.02$ (`0.2754–0.2759` gradient norm).
* **Physical GPU Overhead (`systems_decode_clean`, RTX 4050, $B=4$, $L=1024$ `FP32`):** Measured throughput and peak allocation are consistent with substantial overhead from explicit multi-offset Plücker materialization ($\binom{32}{2} = 496$ coordinates across six offsets per layer) and normalization. At $L = 1024$ in `FP32`, `ChongGrassmannLM` trains at **`11,880.1 tok/s` (`3,473.0 MiB` peak allocated VRAM)**, whereas `Spectral_Fast_FP32` trains at **`18,530.2 tok/s` (`2,631.4 MiB` peak allocated VRAM)** — **1.56x faster** while saving **841.6 MiB of VRAM** (though still behind `Transformer_FP32_SDPA` at `31,027.9 tok/s`, `2,030.9 MiB` and `Transformer_BF16_SDPA` at `69,815.1 tok/s`, `1,622.3 MiB`).
* **Local Window Horizon ($\mathcal{W} \le 16$):** Because Chong's architecture only inspects discrete offsets $\mathcal{W} = \{1, 2, 4, 8, 12, 16\}$, it has zero single-layer receptive field beyond lag 16 (and $6 \times 16 = 96$ tokens stacked across 6 layers); see Paper 1 Tables 2–3 for completed 3-seed MQAR and component ablation results.

Chong's architecture trains stably at tuned learning rates, but is beaten on Wikitext-2 perplexity by a standard Transformer (`246.05` Test) and `SpectralGrassmannLM` (`276.50` Test vs. Chong `322.00` Test at `LR=2e-3`), while paying higher `FP32` memory bandwidth and VRAM cost than `SpectralGrassmannLM` (and requiring no quality ranking against our un-tuned `LR=1e-3` `SimpleGLA` reference at `337.69`).

---

## Act 5: The Bridge to SpectralGrassmannLM

How do we rescue the dream of constant $\mathcal{O}(1)$ memory sequence modeling without falling into Chong's geometric traps?

We make a deliberate mathematical shift: **We leave the curved, non-convex Grassmannian and move into the convex cone of Positive Semi-Definite (PSD) matrices.**

```
+----------------------------------------------------------------------------------------------------+
|                                    ARCHITECTURAL COMPARISON                                        |
+------------------------------------+----------------------------------+----------------------------+
| Component / Failure Mode           | Chong (2025) Grassmann Flows     | SpectralGrassmannLM        |
+------------------------------------+----------------------------------+----------------------------+
| Mathematical Domain                | Curved Grassmannian Gr(2, r)     | Convex Ambient PSD Cone    |
| State Representation               | Unstable Plücker wedge products  | Streaming scatter matrices |
| Collinearity Handling              | Epsilon clamp (O(1/θ) grad spike)| Tikhonov Spectral Operator |
| Sequence Order Tracking            | Antisymmetric wedge + pos_embed  | Orthogonal Cayley Rotors   |
| Multi-Window Accumulation          | Non-closed linear average        | Multi-Slot Gated EMA Scan  |
| Parallelism / Scan Depth           | Local lag window (O(1) depth)    | Affine scan (O(log L) depth)|
| Persistent Decode State (FP32)     | 12.0 KiB local ring (no global)  | 18.0 KiB (12 EMA + 6 ring)  |
+------------------------------------+----------------------------------+----------------------------+
```

1. **Instead of Plücker wedges:** We move to a **convex PSD relaxation** (a change of representation rather than an exact reparameterization of $\mathrm{Gr}(2, r)$), accumulating tokens into an unnormalized sample covariance matrix $S = Z Z^\top$. Because the sum of two positive semi-definite matrices is always positive semi-definite, non-negative linear updates and decaying averages remain strictly inside the PSD cone.
2. **Instead of dividing by area:** We apply the **Tikhonov Spectral Operator** $P_\gamma(S) = S(S + \gamma I)^{-1}$ (Tikhonov & Arsenin, 1977). By the Spectral Theorem, it acts as a smooth Ridge filter on the eigenvalues:

$$
\lambda_i \;\longmapsto\; \frac{\lambda_i}{\lambda_i + \gamma}
$$

   Dominant features are soft-capped at $1.0$, small noise is shrunk to $0.0$, and for full-rank anisotropic inputs the spectral condition number strictly contracts (isotropic matrices remain at $\kappa = 1$). In our local windows ($k=3 < r=8$), the $8\times 8$ scatter matrix $Z Z^\top$ is necessarily rank-deficient, while the $3\times 3$ regularized Gram solve $(Z^\top Z + \gamma I_3)$ stays strictly positive definite with conservative worst-case bound $\kappa_2 \le 1 + 3/\gamma < 3001$ (for $\gamma > 10^{-3}$ and unit-normalized $z_t$).
3. **Instead of order-blind additions:** We transport past tokens using distinct lag-dependent **Orthogonal Cayley Rotors** $Q_\ell \in \mathrm{SO}(r)$ (Helfrich et al., 2018), removing the universal permutation invariance of unweighted scatter sums (without guaranteeing injective encoding for every input) while preserving vector norms ($\|Q_\ell z\|_2 = \|z\|_2$) and total local scatter energy ($\mathrm{tr}(Z Z^\top) \le 3$).

*(For the complete mathematical and systems walkthrough of this solution, continue to [`MATH_PRIMER_SPECTRAL_GRASSMANN_LM.md`](MATH_PRIMER_SPECTRAL_GRASSMANN_LM.md).)*

---

### Prior Work & Source Material
The contribution of `SpectralGrassmannLM` is not any single primitive below, but their integration and controlled empirical evaluation against our independent reimplementation of **Zhang Chong (2025)** ([`arXiv:2512.19428`](https://arxiv.org/abs/2512.19428), *Attention Is Not What You Need: Grassmann Flows as an Attention-Free Alternative for Sequence Modeling*). Note also that Paper 1's symmetric PSD scatter state ($z_t z_t^\top$) trades the unrestricted directional key–value associations of general fast-weight memories ($v_t k_t^\top$) for a structured symmetric spectral representation:
* **Tikhonov Regularization:** Tikhonov & Arsenin (1977), *Solutions of Ill-Posed Problems*.
* **Cayley $\mathrm{SO}(r)$ Orthogonal Transitions:** Helfrich, Willmott, & Ye (2018), *Orthogonal Recurrent Neural Networks with Scaled Cayley Transform* (ICML).
* **Gated Multi-Slot Memory:** Zhang et al. (2024), *Gated Slot Attention for Efficient Linear-Time Sequence Modeling* (NeurIPS).
* **Fast-Weight & Gated Linear Attention:** Schlag et al. (2021, ICML); Yang et al. (2024, ICML, *Gated Linear Attention*).
