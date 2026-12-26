# A 2nd-Year Math & Systems Primer for SpectralGrassmannLM
*Written in the Spirit of Gilbert Strang and 3Blue1Brown*

---

## The Big Picture: Escaping the Memory Prison

In modern deep learning, the defining engineering limitation of the Transformer is not its training time—it is its **runtime inference memory footprint**. 

During autoregressive generation, each new token must attend to all previous tokens. To avoid recalculating past hidden states, the system stores every past Key and Value vector in GPU High Bandwidth Memory (HBM). This Key-Value (KV) cache grows linearly $\mathcal{O}(L)$. At long context lengths, autoregressive decoding can become constrained by KV-cache capacity and memory bandwidth—motivating recurrent alternatives with bounded persistent state (though bounded state alone does not automatically guarantee lower decoding latency).

In [`MATH_PRIMER_CHONG_2025.md`](MATH_PRIMER_CHONG_2025.md), we explored Zhang Chong's ambitious attempt to replace the KV cache by mapping token context to 2D planes on the curved **Grassmannian manifold** $\mathrm{Gr}(2, r)$.

### Developmental Arc: From Raw Plücker Coordinates to the Convex PSD Cone
When trying to extend Chong's local Grassmann layer into a long-range recurrent backbone, three structural walls appeared immediately:
1. **Capturing cross-dimensional features & word order (`SO(r)` Cayley Rotors):** Projecting tokens down to $\mathbb{R}^r$ and naively summing symmetric outer products throws away token arrival order. Rotating lagged window slots ($\ell \in \{0, 1, 2\}$) via norm-preserving $\mathrm{SO}(r)$ Cayley rotors breaks intrinsic permutation invariance while preserving token norms and total local scatter energy ($\mathrm{tr}(Z Z^\top) \le 3$).
2. **Stabilizing collinearity (`PSD` + Tikhonov Ridge):** Moving from curved Plücker wedges to the convex PSD scatter cone with Tikhonov regularization ($P_\gamma(S) = S(S + \gamma I)^{-1}$) guarantees strictly positive definite `3x3` push-through solves (conservative local-Gram conditioning bound $\kappa \le 1 + \|Z\|_2^2/\gamma \le 3001$ in our implementation, upcast to `FP32` or evaluated via closed-form `3x3` adjugate)—at the deliberate cost of bending $P_{\text{loc}}$ off the exact Grassmann manifold into the PSD cone.
3. **Extending beyond local lags (`J=8` Gated EMA Slots):** Because the subset of decomposable Plücker representations is not closed under linear recurrent accumulation without nonlinear re-projection, moving into the convex PSD cone allows $J=8$ parallel gated Exponential Moving Average (EMA) scatter slots ($S_{t,j} = \alpha_{t,j} S_{t-1,j} + \pi_{t,j} z_t z_t^\top$) trained via $\mathcal{O}(\log L)$ associative parallel scans and decoded in a strictly constant `18.0 KiB` persistent recurrent state across 6 layers (`FP32`).

> **Terminology & Lineage Note:** We retain `Grassmann` in `SpectralGrassmannLM` solely to mark its architectural lineage from Chong (2025). Unlike Chong's Plücker-coordinate method on $\mathrm{Gr}(2, r)$, our layer operates inside the convex PSD cone ($0 \preceq P_\gamma(S) \prec I_r$) rather than on classical Grassmann manifolds.

This document walks through the linear algebra, the visual geometry, the systems architecture, and the PyTorch implementation of each mechanism.

---

## Act 0: Visual Walkthrough — Tracing `"the dog bites the man"` Through the Model

Before diving into matrix proofs, let's trace a single 5-word sentence—**`"the dog bites the man"`**—step by step from input text to next-word prediction so you can see where every layer, neuron, and branch lives.

```
Input text:   "the"     "dog"     "bites"     "the"     "man"
Token index:   t=1       t=2        t=3        t=4       t=5
                │         │          │          │         │
                ▼         ▼          ▼          ▼         ▼
        ┌───────────────────────────────────────────────────────┐
        │ 1. Token Embeddings  (shape: [L, D]; no pos_embed)    │
        │    Each word becomes a D-dimensional vector h_t       │
        └───────────────────────────┬───────────────────────────┘
                                    ▼
        ╔═══════════════════════════════════════════════════════╗
        ║  REPEATED 6 LAYERS (Paper 1: 12M params, d=256,       ║
        ║  r=8, k=3, J=8, persistent state = 18.0 KiB in FP32)  ║
        ║                                                       ║
        ║   ┌─── Shared z_t = normalize(W_red h_t, p=2) ─────┐  ║
        ║   ▼                                                ▼  ║
        ║  ┌─────────────────────────┐  ┌────────────────────┐  ║
        ║  │ 2A. LOCAL BRANCH        │  │ 2B. GLOBAL BRANCH  │  ║
        ║  │ (Short-Range Geometry)  │  │ (J=8 EMA Slots)    │  ║
        ║  │ • Per Δ∈{1,2,4,8,12,16}:│  │ • Outer: z_t z_t^T │  ║
        ║  │   [Q_0 z_t, Q_1 z_{t-Δ},│  │ • Route write π_t  │  ║
        ║  │    Q_2 z_{t-2Δ}] (8×3)  │  │ • Decay α_t & scan │  ║
        ║  │ • 3×3 Tikhonov solve    │  │ • Trace-norm + 8×8 │  ║
        ║  │ • vech_iso → 36-D       │  │ • ω_t → vech_iso   │  ║
        ║  └────────────┬────────────┘  └─────────┬──────────┘  ║
        ║               └──────────┬──────────────┘             ║
        ║                          ▼                            ║
        ║    3. Concat [72-D] → W_proj → Gate Γ_t & Post-LN     ║
        ║       h_mix = LN(Γ_t ⊙ h_t + (1 - Γ_t) ⊙ g_t)        ║
        ║                          ▼                            ║
        ║    4. 2-Layer MLP (FFN) + Residual + Post-LN          ║
        ║       h_out = LN(h_mix + FFN(h_mix))                  ║
        ╚══════════════════════════╤════════════════════════════╝
                                   ▼
        ┌───────────────────────────────────────────────────────┐
        │ 5. LM Head Linear (D → Vocab Size, tied to Embed)     │
        │    (optional Final LN if use_final_ln=True)           │
        │    Outputs vocabulary logits (softmax → next-word p)  │
        └───────────────────────────────────────────────────────┘
```

### Step-by-Step Trace at Token $t = 5$ (`"man"`)

1. **Tokenization & Embeddings (Turning Words into Vectors):**
   Each word is mapped to an integer ID and looked up in an embedding table, producing a vector $h_t \in \mathbb{R}^D$ ($D = 256$ in Paper 1's 12M model; no separate positional embedding table is added—Cayley rotors encode local slot identity and EMA decay introduces temporal asymmetry). At $t = 5$, $h_5$ represents `"man"`.

2. **Entering a `SpectralGrassmannLayer` — Two Parallel Branches:**
   Instead of comparing `"man"` to every previous word via an $L \times L$ attention matrix, each layer splits into a **Local Branch** and a **Global Branch**:

   * **Branch 2A — Local Rotated-Subspace Filter (Who is right next to `"man"`?):**
     A linear projection compresses each $D$-dimensional vector down to a tiny bottleneck vector $z_t \in \mathbb{R}^r$ ($r = 8$). At $t = 5$ (`"man"`), for **each** offset $\Delta \in \mathcal{W} = \{1, 2, 4, 8, 12, 16\}$ separately, the local branch builds a $k=3$-column matrix $Z_{t,\Delta} = [Q_0 z_t,\; Q_1 z_{t-\Delta},\; Q_2 z_{t-2\Delta}] \in \mathbb{R}^{8 \times 3}$ (causal lags with $t - \ell\Delta < 1$ are zero-padded *after* $W_{\mathrm{red}}$ and normalization so $Q_\ell \cdot 0 = 0$, and all six offsets are averaged with fixed denominator `6`):
     - For $\Delta = 1$: fetches $z_5$ (`"man"`), $z_4$ (`"the"`), $z_3$ (`"bites"`).
     - For $\Delta = 2$: fetches $z_5$ (`"man"`), $z_3$ (`"bites"`), $z_1$ (`"the"`).
     - For $\Delta = 4$: fetches $z_5$ (`"man"`), $z_1$ (`"the"`), $0$.

     To keep word order straight—so `"dog bites man"` $\neq$ `"man bites dog"`—each window slot $\ell \in \{0, 1, 2\}$ is rotated by a shared cumulative orthogonal **Cayley Rotor** $Q_0 = I_8, Q_\ell = Q_{\ell-1} R_\ell \in \mathrm{SO}(8)$ ($k - 1 = 2$ learned rotations per layer). For each of the 6 offsets $\Delta$, the model solves a tiny, strictly positive definite $3 \times 3$ Tikhonov system to produce an $8 \times 8$ symmetric feature matrix, averages across $\mathcal{W}$, and flattens its $36$ unique upper-triangular numbers via `vech_iso` for fusion with the global branch.

   * **Branch 2B — Global 8-Slot Gated EMA Memory (Long-Range Context):**
     Linear projections turn `"man"` ($h_5$) into a softmax **write router** $\pi_5 \in \Delta^7$, **read router** $\omega_5 \in \Delta^7$, and **retention gates** $\alpha_{5, j} \in (0, 0.999)$ across $J = 8$ parallel $8 \times 8$ PSD memory slots:
     - Fast-decaying slots ($\alpha$ small) focus on recent syntax (`"bites the"`).
     - Slow-decaying slots ($\alpha$ near $0.999$) can retain contributions from earlier tokens (`"dog"` from $t=2$, or entities beyond the local 32-token horizon) over longer horizons, though later writes can interfere and effective retrieval is empirically measured (Act 7).
     - Each slot updates its running $8 \times 8$ scatter matrix, applies readout-only trace normalization $\tilde{S}_{5,j} = S_{5,j}/\max(\mathrm{tr}(S_{5,j})/r, 1)$ plus an $8 \times 8$ Tikhonov filter $P_{\mathrm{slot}, 5, j}$, and pools across slots via $\omega_5$:

$$
S_{5, j} = \alpha_{5, j} S_{4, j} + \pi_{5, j} z_5 z_5^\top, \qquad P_{\mathrm{glob}, 5} = \sum_{j=1}^8 \omega_{5, j}\, \tilde{S}_{5, j}\left(\tilde{S}_{5, j} + \gamma_j I_8\right)^{-1}
$$

3. **Gated Fusion + Post-LN:**
   The Local ($36$-D) and Global ($36$-D) `vech_iso` vectors are concatenated ($72$-D), projected to $g_5 = W_{\mathrm{proj}}[f_{\mathrm{loc}, 5};\, f_{\mathrm{glob}, 5}] \in \mathbb{R}^D$, blended with $h_5$ via a learned sigmoid gate $\Gamma_5$, and normalized: $h_{\mathrm{mix}, 5} = \mathrm{LN}(\Gamma_5 \odot h_5 + (1 - \Gamma_5) \odot g_5)$.

4. **Post-LN Feed-Forward MLP (Where Traditional "Neurons" Live):**
   Just like a standard Transformer block, every token passes independently through a 2-layer dense neural network ($D \to 4D \to$ GELU $\to D$) with a residual connection and Post-LN: $h_{\mathrm{out}, 5} = \mathrm{LN}(h_{\mathrm{mix}, 5} + \mathrm{FFN}(h_{\mathrm{mix}, 5}))$.

5. **Stacking Layers & Predicting the Next Word:**
   This updated vector passes through all $L_{\mathrm{layers}} = 6$ layers. Finally, the **LM Head** (one linear layer from $D = 256$ to vocabulary size $V = 30522$, weight-tied to the token embedding table) scores every word in the dictionary to predict what comes after `"the dog bites the man"` (e.g., `"."`, `"on"`, `"and"`).

---

## Act 1: Gilbert Strang's Favorite Matrix — The Ambient PSD Cone $S = Z Z^\top$

### 1. The Streaming Scatter Matrix
In sophomore linear algebra, Professor Gilbert Strang always emphasizes one special matrix product above all others:

$$
S = Z Z^\top
$$

where $Z \in \mathbb{R}^{r \times k}$ is a matrix whose columns are $k$ token feature vectors $[z_1, z_2, \dots, z_k]$, each in a low-dimensional bottleneck space $\mathbb{R}^r$ (in our architecture, $r = 8$ and $k = 3$).

Notice what this matrix represents:

$$
S = \sum_{i=1}^k z_i z_i^\top
$$

It is an **uncentered scatter matrix** (unnormalized second-moment matrix), accumulating directional feature energy across the window without subtracting the mean.

### 2. Two Fundamental Properties of $Z Z^\top$
Every student of linear algebra learns two ironclad facts about $S = Z Z^\top$:
1. **It is always Symmetric:** $S^\top = (Z Z^\top)^\top = Z Z^\top = S$.
2. **It is always Positive Semi-Definite ($S \succeq 0$):** For any non-zero vector $x \in \mathbb{R}^r$:

$$
x^\top S x = x^\top (Z Z^\top) x = (Z^\top x)^\top (Z^\top x) = \Vert Z^\top x\Vert_2^2 \ge 0
$$

   Geometrically, the quadratic form $x^\top S x$ represents "energy" or "variance"—it can never be negative. By the Spectral Theorem, all of its eigenvalues are real and non-negative:

$$
\lambda_i \ge 0 \quad \text{for all } i \in \{1, \dots, r\}
$$

### 3. Why the PSD Cone Fits Additive Recurrent Memory
Why is this space—denoted $\mathrm{Sym}_r^+(\mathbb{R})$—so much better for deep learning than Chong's Grassmannian?

```
    THE CURVED MANIFOLD (Chong)              THE CONVEX CONE (Ours)
         . - ~ ~ ~ - .                            \           /
     . '       * A     ' .                         \  * A+B  /  (Safe to add,
   /           |           \                        \  / \  /    average, and
  |     * (A+B)/2 (off!)    |                        * A  * B    decay states!)
   \           |           /                          \   /
     . _       * B     _ .                             \ /
         ' - _ _ _ - '                                  0 (Apex)
  Midpoint falls off the manifold!             Every αA + βB (α,β≥0) stays inside!
```

* **The Grassmannian is Non-Convex:** If you average two points on the Grassmannian, the result tunnels off the manifold and violates the Plücker relations.
* **The PSD Cone is Convex:** If $A$ and $B$ are positive semi-definite, then any non-negative linear combination is *guaranteed* to remain positive semi-definite:

$$
A \succeq 0, \; B \succeq 0, \; \alpha, \beta \ge 0 \implies \alpha A + \beta B \succeq 0
$$

  This means we can exponentially decay, linearly average, or dynamically scan states over time, and **we will never leave the PSD cone** (note that convex closure guarantees PSD membership, not bounded magnitude—readout trace normalization handles scale control in Act 6).
* **Constant Size:** The matrix $S$ is always strictly $r \times r$ ($8 \times 8 = 64$ numbers), regardless of whether you have processed 3 tokens or 300,000 tokens.

---

## Act 2: The Tikhonov Spectral Operator — Ridge Filtering on the Matrix Spectrum

### 1. The Problem with Raw Covariances
In our local windows ($k = 3$ tokens in $\mathbb{R}^8$), $S = Z Z^\top$ is **necessarily rank-deficient**: $\mathrm{rank}(S) \le \min(8, 3) = 3$, leaving at least five zero eigenvalues even when all three tokens are linearly independent. If $k = 3$ tokens are collinear, the rank drops to $1$ and seven eigenvalues are zero! Note that while unit-normalized local windows have bounded energy ($\mathrm{tr}(S) \le 3$, $\|S\|_2 \le 3$), long-horizon unnormalized global EMA states (Act 6) can also grow without bound as $\alpha \to 1$.

In classical machine learning, people often turn to **Principal Component Analysis (PCA)** or **Truncated SVD** to handle low-rank matrices. In truncated SVD, you compute the eigenvalues and apply a hard threshold:

$$
f(\lambda) = \begin{cases} 1 & \text{if } \lambda \ge \text{threshold} \\ 0 & \text{if } \lambda < \text{threshold} \end{cases}
$$

While a fixed-rank orthogonal projector is smooth wherever the eigengap $\lambda_k - \lambda_{k+1} > 0$ is well separated, it **becomes discontinuous—and destabilizes backpropagation—whenever eigenvalues cross the cutoff or the eigengap closes ($\lambda_k - \lambda_{k+1} \to 0$)**.

### 2. The Tikhonov Operator: $P_\gamma(S) = S(S + \gamma I_r)^{-1}$
Instead of a discontinuous step function, we introduce a smooth, continuous rational filter using classical **Tikhonov regularization** (Tikhonov & Arsenin, 1977)—the matrix-spectrum cousin of the L2 / Ridge penalty taught in applied deep learning (Howard & Gugger, 2020) to keep weights from blowing up. We define the **Tikhonov Spectral Operator**:

$$
P_\gamma(S) := S (S + \gamma I_r)^{-1}, \quad \gamma > 0
$$

where $\gamma$ is a strictly positive, learnable regularization parameter (parameterized as $\gamma = \mathrm{softplus}(\theta_\gamma) + 10^{-3}$ in `spectral_grassmann/layers.py`).

### 3. What Does This Do to the Eigenvalues?
Let's use the **Spectral Theorem**. Because $S$ is symmetric, we can diagonalize it with an orthogonal matrix of eigenvectors $Q$:

$$
S = Q \Lambda Q^\top = Q \begin{bmatrix} \lambda_1 & & 0 \\ & \ddots & \\ 0 & & \lambda_r \end{bmatrix} Q^\top
$$

Now substitute this decomposition into $P_\gamma(S)$:

$$
P_\gamma(S) = \left( Q \Lambda Q^\top \right) \left( Q \Lambda Q^\top + \gamma Q I Q^\top \right)^{-1}
$$

Factoring out $Q$ and $Q^\top$:

$$
P_\gamma(S) = Q \left[ \Lambda (\Lambda + \gamma I)^{-1} \right] Q^\top = Q \begin{bmatrix} \frac{\lambda_1}{\lambda_1 + \gamma} & & 0 \\ & \ddots & \\ 0 & & \frac{\lambda_r}{\lambda_r + \gamma} \end{bmatrix} Q^\top
$$

Every single eigenvalue $\lambda_i$ is mapped through the smooth rational curve:

$$
f_\gamma(\lambda) = \frac{\lambda}{\lambda + \gamma}
$$

```
 Eigenvalue Response μ = λ / (λ + γ)
   1.0 +---------------------------------------------+ (Soft Ceiling: μ → 1.0
       |                                             |  as λ → ∞)
   0.8 |                                        ...--|  μ(4γ) = 0.80
       |                          .....---------     |  μ(3γ) = 0.75
   0.6 |                ...-------                   |  μ(2γ) = 0.67
       |          ..----                             |  μ(γ)  = 0.50
   0.4 |       .-                                    |
       |     /                                       |
   0.2 |   /   (Smooth slope: gradients flow freely!)|
   0.0 +--/------------------------------------------+
       0          γ         2γ        3γ        4γ
                           Raw Eigenvalue λ
```

Look at how beautifully this behaves:
1. **High-Energy Features ($\lambda \gg \gamma$):** As $\lambda \to \infty$, $\frac{\lambda}{\lambda + \gamma} \to 1.0$. Dominant features (like common punctuation or frequent stopwords) are naturally soft-capped at $1.0$, preventing exploding activations.
2. **Low-Energy Noise ($\lambda \ll \gamma$):** As $\lambda \to 0$, $\frac{\lambda}{\lambda + \gamma} \to 0.0$. Unused directions or numerical noise smoothly shrink to zero.
3. **Always Invertible:** Because $\gamma > 0$ and $\lambda_i \ge 0$, every diagonal element of $(S + \gamma I)$ is at least $\gamma$. The determinant is $\prod (\lambda_i + \gamma) \ge \gamma^r > 0$. **Division by zero is mathematically impossible.**

### 4. Operator vs. Projector: A Crucial Distinction
In formal differential geometry, an orthogonal projector must be **idempotent**: $P^2 = P$. This requires eigenvalues to be strictly binary: either $0$ or $1$.
Because our eigenvalues $\mu_i = \frac{\lambda_i}{\lambda_i + \gamma}$ lie in the half-open interval $[0, 1)$, $P_\gamma(S)^2 \neq P_\gamma(S)$ for any nonzero $S \succeq 0$. 

Therefore, $P_\gamma(S)$ is **not** an orthogonal projector—it is a **regularized spectral operator** (or soft spectral filter). For any fixed $\gamma > 0$, it maps PSD matrices smoothly to bounded operators ($0 \preceq P_\gamma(S) \prec I_r$) with finite derivative sensitivity bounded by $f_\gamma'(\lambda) = \frac{\gamma}{(\lambda + \gamma)^2} \le \frac{1}{\gamma}$ (and Fréchet derivative $\Vert DP_\gamma(S)[H] \Vert_2 \le \Vert H \Vert_2 / \gamma$). Note that sensitivity can still grow as $\gamma \to 10^{-3}$, so end-to-end gradient stability remains an empirical property of the full architecture.

---

### Theorem 1: Condition Number Contraction
In numerical analysis, the **condition number** $\kappa(S) = \frac{\lambda_{\max}}{\lambda_{\min}}$ measures how close a matrix is to numerical instability. A huge condition number means small perturbations blow up into massive output errors.

> **Theorem (Contraction):** For any positive definite matrix $S \succ 0$ with $\lambda_{\max} > \lambda_{\min} > 0$ and any regularizer $\gamma > 0$, the condition number of the regularized operator $\kappa(P_\gamma(S))$ is strictly smaller than the condition number of the raw matrix $\kappa(S)$:
>

$$
\kappa(P_\gamma(S)) < \kappa(S)
$$

*Proof:*

$$
\kappa(P_\gamma(S)) = \frac{\mu_{\max}}{\mu_{\min}} = \frac{\frac{\lambda_{\max}}{\lambda_{\max} + \gamma}}{\frac{\lambda_{\min}}{\lambda_{\min} + \gamma}} = \left(\frac{\lambda_{\max}}{\lambda_{\min}}\right) \cdot \left(\frac{\lambda_{\min} + \gamma}{\lambda_{\max} + \gamma}\right) = \kappa(S) \cdot \left(\frac{\lambda_{\min} + \gamma}{\lambda_{\max} + \gamma}\right)
$$

Because $\lambda_{\min} < \lambda_{\max}$, the multiplier is strictly less than 1:

$$
\frac{\lambda_{\min} + \gamma}{\lambda_{\max} + \gamma} < 1 \implies \kappa(P_\gamma(S)) < \kappa(S) \quad \blacksquare
$$

**What this means for software (and rank-deficient scope):** On the positive-eigenvalue subspace, the operator compresses the spectrum toward unity. When $S = Z Z^\top$ is necessarily rank-deficient ($k=3 < r=8$), $P_\gamma(S)$ retains at least five zero eigenvalues so $\kappa(P_\gamma(S)) = \infty$; the practical conditioning bound applies to the strictly positive definite linear systems actually solved—$Z^\top Z + \gamma I_k$ (and $S + \gamma I_r$)—which satisfy $\kappa \le 1 + \Vert Z\Vert_2^2 / \gamma$. Because `layers.py` enforces $\gamma = \mathrm{softplus}(\theta_\gamma) + 10^{-3} > 10^{-3}$ and unit-normalized local tokens satisfy $\Vert Z\Vert_2^2 \le 3$, this gives a conservative exact-arithmetic local Gram ceiling $\kappa(Z^\top Z + \gamma I_k) \le 3001$ regardless of what AdamW learns (note that this local bound does not apply automatically to unnormalized global EMA states prior to readout trace normalization; the dual system is slightly tighter whenever $\sigma_{\min}(Z) > 0$, while push-through's primary win is reducing solve dimension from $8\times 8$ to $3\times 3$).

---

## Act 3: The Push-Through Gram Identity — Inverting $3 \times 3$ Instead of $8 \times 8$

### 1. The Dimensional Dilemma
Computing $P_\gamma(S) = Z Z^\top (Z Z^\top + \gamma I_r)^{-1}$ requires inverting an $r \times r$ matrix ($8 \times 8$). 
Inverting an $r \times r$ matrix takes $\mathcal{O}(r^3)$ arithmetic FLOPs. 
While $8 \times 8$ is modest, what if we wanted $r = 64$ or $r = 128$? 

Here is the brilliant realization from sophomore linear algebra: Our token window only contains $k = 3$ tokens! $Z$ is tall and skinny: shape $r \times k$ ($8 \times 3$). 
The rank of $Z Z^\top$ can never be larger than $k = 3$. Why are we inverting an $8 \times 8$ matrix when the underlying information is only 3-dimensional?

### 2. The Push-Through Identity (Dual Kernel Ridge Regression)
There is a famous matrix identity—a cousin of the Woodbury matrix inversion lemma—known as the **Push-Through Identity**:

$$
Z Z^\top (Z Z^\top + \gamma I_r)^{-1} = Z (Z^\top Z + \gamma I_k)^{-1} Z^\top
$$

* **Look at the Left Side (Primal):** Inverts $(Z Z^\top + \gamma I_r)$, which has shape $r \times r$ ($8 \times 8$).
* **Look at the Right Side (Dual):** Inverts $(Z^\top Z + \gamma I_k)$, which has shape $k \times k$ (**$3 \times 3$**)!

In machine learning, this is the exact same duality that connects Primal Ridge Regression to Dual Kernel Ridge Regression. $Z^\top Z$ is the **Gram matrix** of inner products between our $k = 3$ tokens:

$$
K_{ab} = z_a^\top z_b \quad \text{for } a, b \in \{1, 2, 3\}
$$

### 3. The Computational Win
Factorizing a $3 \times 3$ matrix takes $\sim \frac{2}{3} \cdot 3^3 = 18$ FLOPs vs. $\sim \frac{2}{3} \cdot 8^3 \approx 341$ FLOPs for $8 \times 8$ ($\approx 19\times$ LU factorization scaling). Accounting for forming $Z^\top Z$ and projecting $Z M$, total arithmetic work drops to `~690` vs. `~1,749` FLOPs for a primal `solve` (`~2.5×` fewer) or `~2,773` FLOPs for an explicit primal `inv` (`~4.0×` fewer); actual GPU speedup depends on batching, precision, and kernel-launch overhead. Note that `torch.linalg.solve` solves the $3 \times 3$ linear system directly without constructing an explicit inverse (while `Spectral Fast` uses a closed-form $3 \times 3$ adjugate inverse).

Here is the exact reference implementation from `spectral_grassmann/projectors.py`:
```python
def tikhonov_push_through(Z: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    # Z has shape [Batch, Length, r, k]  (e.g., [16, 128, 8, 3])
    k = Z.size(-1)
    orig_dtype = Z.dtype
    Z_f = Z.float() if orig_dtype in (torch.float16, torch.bfloat16) else Z
    gamma_f = gamma.float() if orig_dtype in (torch.float16, torch.bfloat16) else gamma
    I_k = torch.eye(k, device=Z.device, dtype=Z_f.dtype)

    # Compute 3x3 Gram matrix (FP32 upcast) and solve 3x3 linear system
    gram = Z_f.transpose(-1, -2) @ Z_f + gamma_f * I_k
    P_loc = Z_f @ torch.linalg.solve(gram, Z_f.transpose(-1, -2))

    # Symmetrize to reduce floating-point asymmetry and cast back to input dtype
    P_loc = 0.5 * (P_loc + P_loc.transpose(-1, -2))
    return P_loc.to(orig_dtype)
```

### 4. Unpacking "Strictly Positive Definite 3×3 Solves" and "Bending Off the Grassmann Manifold"
The Developmental Arc summary states that Tikhonov regularization guarantees Strictly Positive Definite `3x3` solves (upcast to `FP32` or evaluated via closed-form `3x3` adjugate)—at the deliberate cost of bending $P_{\mathrm{loc}}$ off the exact Grassmann manifold whenever lags are collinear. Here is what each piece of that engineering tradeoff means:

1. **Why is the `3x3` matrix Strictly Positive Definite (SPD)?**
   For any $Z \in \mathbb{R}^{r \times 3}$, the raw Gram matrix $Z^\top Z$ is Positive Semi-Definite ($\lambda_i \ge 0$). Adding $\gamma I_3$ with $\gamma > 0$ shifts every eigenvalue up by $\gamma$:

$$
\lambda_i(Z^\top Z + \gamma I_3) = \lambda_i(Z^\top Z) + \gamma \ge \gamma > 0
$$

   Because every eigenvalue is strictly positive, $K = Z^\top Z + \gamma I_3$ is **Strictly Positive Definite**—always invertible, even if two or all three lag tokens are identical ($\lambda_2 = \lambda_3 = 0$).
2. **Why upcast to `FP32` or use a closed-form `3x3` adjugate?**
   In 16-bit training (`BF16`/`FP16`), reduced mantissa precision (7 bits in `BF16`, 10 bits in `FP16`) can round small off-diagonal differences unevenly or fail inside generic `linalg.solve` kernels. Upcasting just the tiny `3x3` matrix (`9` numbers) to `FP32` keeps the solve accurate at negligible memory cost. Better yet, for a `3x3` matrix you do not need an iterative LU/Cholesky loop at all: Cramer's rule gives the inverse in closed form via the $3 \times 3$ **adjugate** (cofactor transpose):

$$
K^{-1} = \frac{1}{\det(K)} \mathrm{adj}(K), \qquad \det(K) \ge \gamma^3 > 0
$$

   This avoids general-purpose factorization overhead in register-level multiply-add arithmetic, though finite-precision determinant cancellation still requires `FP32` precision and unit-test validation against `torch.linalg.solve`.
3. **Why does this bend the local operator off the exact Grassmann manifold?**
   An **exact** orthogonal projector $P \in \mathrm{Gr}(3, r)$ must satisfy two rigid rules: (a) **idempotence** ($P^2 = P$, meaning every eigenvalue is strictly $1$ or $0$), and (b) **fixed rank** ($\mathrm{rank}(P) = 3$).
   Under Tikhonov regularization, the nonzero eigenvalues of $P_{\mathrm{loc}} = Z(Z^\top Z + \gamma I_3)^{-1} Z^\top$ are $\mu_i = \frac{\lambda_i}{\lambda_i + \gamma} \in (0, 1)$:
   * Since $\mu_i < 1$, $P_{\mathrm{loc}}^2 \neq P_{\mathrm{loc}}$ (applying $P_{\mathrm{loc}}$ twice shrinks energy by $\mu_i^2 < \mu_i$).
   * When lags become collinear ($\lambda_2 \to 0$ or $\lambda_3 \to 0$), $\mu_i$ smoothly shrinks toward $0$ instead of snapping to $1$ across a $0/0$ singularity.
   Geometrically, $P_{\mathrm{loc}}$ leaves the curved Grassmannian surface $\mathrm{Gr}(3, r)$ and bends inward into the convex PSD cone ($0 \preceq P_{\mathrm{loc}} \prec I_r$). Giving up exact projector idempotence for all nonzero inputs (whenever $\gamma > 0$) is the deliberate price we pay for a smooth operator with ridge-bounded sensitivity.

---

## Act 4: Cayley Rotors — Multi-Dimensional RoPE over $\mathrm{SO}(r)$

### 1. The "Dog Bites Man" Problem
In Act 1, we saw that raw outer products are commutative:

$$
z_{\text{dog}} z_{\text{dog}}^\top + z_{\text{bites}} z_{\text{bites}}^\top + z_{\text{man}} z_{\text{man}}^\top = z_{\text{man}} z_{\text{man}}^\top + z_{\text{bites}} z_{\text{bites}}^\top + z_{\text{dog}} z_{\text{dog}}^\top
$$

If we simply accumulate outer products, our model cannot distinguish between *"dog bites man"* and *"man bites dog"*.

We need a way to encode token arrival order. 
In Transformers, **Rotary Position Embeddings (RoPE)** rotate 2D query-key slices by an angle proportional to position. But here, our tokens live in an 8-dimensional space $\mathbb{R}^8$. We need a transformation that:
1. Rotates vectors across multiple dimensions simultaneously.
2. Strictly preserves token norms ($\Vert Q_\ell z\Vert_2 = \Vert z\Vert_2$) and total local scatter energy ($\mathrm{tr}(Z Z^\top) = \sum_{\ell=0}^2 \Vert z_{t-\ell\Delta}\Vert_2^2 \le 3$), so vectors neither explode nor vanish.
3. Applies distinct learned orthogonal transformations ($Q_0 \neq Q_1 \neq Q_2$) across window slots, breaking the intrinsic permutation invariance of unrotated covariance accumulation (even commuting distinct rotations break permutation invariance).

This requires an **orthogonal rotation matrix** $R \in \mathrm{SO}(r)$ where $R^\top R = I_r$ and $\det(R) = +1$.

### 2. The Optimization Roadblock
Here is the engineering catch: **How do you learn an orthogonal matrix using gradient descent?**
If you treat $R$ as an unconstrained $8 \times 8$ weight matrix and take a gradient step $R_{\text{new}} = R - \eta \nabla L$, the new matrix $R_{\text{new}}$ is immediately **non-orthogonal**! Vector norms will begin to drift, destabilizing deep layers.

### 3. The Cayley Transform: Unconstrained Skew to Pure Rotation
Arthur Cayley discovered a magnificent bridge in 1846, later adapted for stable orthogonal recurrent neural networks (Helfrich et al., 2018):
Take any **skew-symmetric matrix** $A$ (where $A^\top = -A$). 
A skew-symmetric matrix has zeros on its diagonal, and the lower triangle is simply the negative of the upper triangle. For $r = 8$, it has only $\binom{8}{2} = 28$ free parameters.

Now compute the rational matrix fraction (matching `spectral_grassmann/rotors.py` and Paper 1):

$$
R = (I_r - A)^{-1}(I_r + A)
$$

* **Linear Algebra Proof of Orthogonality:** Let's verify that $R^\top R = I$:

$$
R^\top = \left[ (I - A)^{-1}(I + A) \right]^\top = (I + A)^\top (I - A)^{-\top} = (I - A)(I + A)^{-1}
$$

  Because $(I - A)$ and $(I + A)$ commute with each other:

$$
R^\top R = (I - A)(I + A)^{-1}(I - A)^{-1}(I + A) = (I - A)(I - A)^{-1}(I + A)^{-1}(I + A) = I \cdot I = I \quad \blacksquare
$$

* **Why is $(I - A)$ Always Invertible?**
  The eigenvalues of any real skew-symmetric matrix $A$ are purely imaginary: $\pm i \alpha_j$ ($\alpha_j \in \mathbb{R}$).
  Therefore, the eigenvalues of $(I - A)$ are $1 \mp i \alpha_j$. 
  The absolute value of these eigenvalues is:

$$
|1 \mp i \alpha_j| = \sqrt{1 + \alpha_j^2} \ge 1.0
$$

  The eigenvalues can **never equal zero**! $(I - A)$ is unconditionally, stably invertible for any parameter values gradient descent chooses.
* **Determinant $+1$ and Coverage:** Because $\det(I_r + A) = \det((I_r + A)^\top) = \det(I_r - A)$, we have $\det(R) = \det(I_r - A)^{-1}\det(I_r + A) = +1$, so $R \in \mathrm{SO}(r)$ in exact arithmetic. The Cayley image covers the dense open subset of $\mathrm{SO}(r)$ excluding rotations with an eigenvalue of $-1$ ($\det(I_r + R) = 0$).

Here is the reference implementation from `spectral_grassmann/rotors.py`:
```python
class SkewSymmetricGenerator(nn.Module):
    def __init__(self, r: int):
        super().__init__()
        self.r = r
        # Only r*(r-1)//2 free parameters! (28 parameters for r=8)
        self.skew_params = nn.Parameter(torch.zeros(r * (r - 1) // 2))
        rows, cols = torch.triu_indices(r, r, offset=1)
        self.register_buffer('rows', rows)
        self.register_buffer('cols', cols)

    def forward(self) -> torch.Tensor:
        A = torch.zeros(self.r, self.r, device=self.skew_params.device, dtype=self.skew_params.dtype)
        A[self.rows, self.cols] = self.skew_params
        A[self.cols, self.rows] = -self.skew_params  # A is strictly skew-symmetric!
        I = torch.eye(self.r, device=A.device, dtype=A.dtype)
        
        # Cayley transform: orthogonal in exact arithmetic (no matrix exponentials)
        return torch.linalg.solve(I - A, I + A)
```

*(Note: Production `spectral_grassmann/layers.py` + `build_cumulative_rotors` in `rotors.py` use a bounded skew map $A_\ell = 2\tanh(\frac{1}{2}(S_\ell - S_\ell^\top))$ with small random initialization $S_\ell \sim \mathcal{N}(0, 0.05^2)$ and `FP32` upcasting for the Cayley solve.)* By applying $k - 1 = 2$ shared cumulative rotations $Q_0 = I_r, Q_\ell = Q_{\ell-1} R_\ell$ to each window position $\ell \in \{0, 1, 2\}$ across offsets $\Delta \in \mathcal{W}$, older tokens within each local window rotate along smooth multidimensional trajectories before entering the covariance accumulator. Distinct slot-dependent rotations remove the universal permutation invariance of unweighted scatter sums (without guaranteeing injective encoding for every input).

---

## Act 5: Isometric Half-Vectorization (`vech_iso`) — Folding Symmetric Matrices

Our spectral operator $P_\gamma(S)$ is an $8 \times 8$ symmetric matrix (64 numbers). 
Because $P = P^\top$, more than half the numbers are redundant duplicates ($P_{ij} = P_{ji}$). 
To pass this state into standard Feed-Forward Networks (FFNs), we want to flatten it into a compact 1D vector.

* **The Naive Mistake:** If you just grab the upper triangle, you get $\frac{r(r+1)}{2} = \frac{8 \times 9}{2} = 36$ numbers. But notice what happens to distances!
  In matrix space, the natural inner product between two symmetric matrices is the **Frobenius trace inner product**:

$$
\langle A, B \rangle_F = \mathrm{Tr}(A B) = \sum_{i=1}^r A_{ii} B_{ii} + 2 \sum_{i < j} A_{ij} B_{ij}
$$

  Notice that off-diagonal terms appear **twice** (once for $(i, j)$ and once for $(j, i)$).
* **The Isometric Solution:** To make the Euclidean dot product of our flattened vector equal the true Frobenius inner product in matrix space, we scale off-diagonal elements by $\sqrt{2}$:

$$
\mathrm{vech}_{\text{iso}}(A) = \left[ A_{11}, \; \sqrt{2} A_{12}, \; \sqrt{2} A_{13}, \; \dots, \; \sqrt{2} A_{18}, \; A_{22}, \; \sqrt{2} A_{23}, \; \dots, \; A_{88} \right] \in \mathbb{R}^{36}
$$

Because $(\sqrt{2} A_{ij}) (\sqrt{2} B_{ij}) = 2 A_{ij} B_{ij}$, the vector dot product matches the matrix trace inner product **isometrically**. This preserves Frobenius inner products and distances before learned projection, giving downstream linear layers a geometrically faithful coordinate representation.

---

## Act 6: Hardware Scaling & Recurrent Inference — The Constant-Memory Dream

Now let's examine the computer systems reality. How does this architecture run on a GPU?

### 1. Training Parallelization: The Associative Affine Scan — $\mathcal{O}(\log L)$ Depth
During training, we want to accumulate token covariance across time using an input-gated Exponential Moving Average (EMA) with independent softmax write routing $\pi_{t, j} = [\mathrm{softmax}(W_\pi h_t)]_j$ across $J = 8$ parallel memory slots (cf. Gated Slot Attention; Zhang et al., 2024):

$$
S_{t, j} = \alpha_{t, j} S_{t-1, j} + \pi_{t, j} z_t z_t^\top
$$

If we had to evaluate this recurrence sequentially step-by-step with a `for` loop, training would be unbearably slow on a GPU — requiring $\mathcal{O}(L)$ sequential steps.

However, each slot update is an **affine map** $F_t(S) = a_t S + B_t$ with $a_t = \alpha_{t, j}$ and $B_t = \pi_{t, j} z_t z_t^\top$, where $(a_t, B_t)$ depend only on the input $h_t$ (not $S_{t-1, j}$). Affine-map pairs compose **associatively**:

$$
(a_2, B_2) \circ (a_1, B_1) = (a_2 a_1,\; a_2 B_1 + B_2)
$$

*(Crucially, readout trace normalization $\tilde{S}_{t,j} = S_{t,j} / \max(\mathrm{tr}(S_{t,j})/r, 1)$ executes strictly at **readout**, bounding $\mathrm{tr}(\tilde{S}_{t,j}) \le r$ and $\Vert\tilde{S}_{t,j}\Vert_2 \le r$ without disrupting the affine scan recurrence.)*

Just like a prefix-sum algorithm in parallel data structures (Blelloch, 1990), an associative recurrence can be evaluated using a **parallel prefix scan** (a binary reduction tree). On a sequence of length $L = 2048$, while a sequential loop takes 2048 steps, a parallel prefix scan evaluates the entire sequence in just:

$$
\log_2(2048) = 11 \text{ parallel steps!}
$$

This yields $\mathcal{O}(\log L)$ parallel dependency depth with linear/near-linear work. Paper 1 executes this via a pure-PyTorch Blelloch-style scan (`associative_affine_scan` in `spectral_grassmann/projectors.py`), so actual GPU throughput depends on kernel overhead, batching, and memory traffic rather than ideal depth alone.

### 2. Autoregressive Inference: $\mathcal{O}(1)$ Persistent State in Sequence Length
During text generation, the parallel scan collapses into a simple constant-time recurrence. 
Instead of maintaining an expanding KV-cache of past token vectors, the model maintains only:
1. **Global Multi-Slot EMA State:** $J = 8$ slots of $8 \times 8$ covariance matrices per layer.
2. **Local Token Ring Buffer:** A sliding window of the last $(k-1)\cdot\max(\mathcal{W}) = 2 \times 16 = 32$ reduced tokens ($32 \times 8$ floats) per layer.

Let's calculate the exact memory footprint across a 6-layer model in `FP32` precision:
* **Global EMA State:** $6 \text{ layers} \times 8 \text{ slots} \times (8 \times 8 \text{ floats}) \times 4 \text{ bytes} = 12288 \text{ bytes} = \mathbf{12.0\,\text{KiB}}$.
* **Local Ring Buffer:** $6 \text{ layers} \times 32 \text{ tokens} \times 8 \text{ floats} \times 4 \text{ bytes} = 6144 \text{ bytes} = \mathbf{6.0\,\text{KiB}}$.
* **Total Across All 6 Layers:**

$$
\text{Total Recurrent State} = 18432\text{ bytes} = \mathbf{18.0\,\text{KiB}} \quad (\text{theoretical }\mathbf{9.0\,\text{KiB}} \text{ in BF16})
$$

Whether generating token 10 or token 100,000, **persistent recurrent state is permanently frozen at `18.0 KiB`** (excluding model weights and temporary activations; physical GPU VRAM is `54.1 MiB` steady-state in `model.step()` across $L=128 \to 4096$, measured after a fixed 32-token warmup where the 32-token ring buffer is full and all state shapes are invariant to $L$).

---

## Act 7: Clean Empirical Evaluation (Matched Tuning, Multi-Seed & Systems Telemetry)

### 1. Matched `LR × Dropout` Tuning & 3-Seed Wikitext-2 Benchmark ($N=3$ Seeds: 42, 1337, 2026; 12 Epochs, $B=32$, `FP32`)
After initial LR exploration (`3e-4..1e-3`) followed by a wired-dropout sweep over `LR ∈ {1e-3, 2e-3}` (`patch_c2_dropout_lr.json`, with active dropout verified via pre-flight unit tests; `SimpleGLA` reference at `1e-3`):

| Architecture | Tuned Config | 3-Seed Val PPL ($\mu \pm s$) | 3-Seed Test PPL ($\mu \pm s$) | Decoding State (`FP32`) |
| :--- | :---: | :---: | :---: | :---: |
| **`ChongGrassmannLM`** | `(2e-3, 0.1)` | `314.25 ± 1.90` | `322.00 ± 0.50` | `12.0 KiB` local ring buffer |
| **`SpectralGrassmannLM` (Ours)** | `(2e-3, 0.2)` | **`264.43 ± 4.41`** | **`276.50 ± 3.91`** | **`18.0 KiB`** (`85.3×` smaller @ $L=128$) |
| **`TransformerLM` (Post-LN, SDPA)** | `(2e-3, 0.1)` | **`238.25 ± 0.76`** | **`246.05 ± 1.83`** | $\mathcal{O}(L)$ KV-cache (`1,536 KiB` @ $L=128$) |
| **`SimpleGLA` (`O(1)` unchunked ref.)** | `(1e-3, 0.1)` | `323.01 ± 5.66` | `337.69 ± 4.61` | `384.0 KiB` (`21.3×` larger than Spectral) |

* **Honest Accuracy-vs.-Memory Trade-Off & Higher-LR Stability:** At `LR=2e-3` ($N=3$), `SpectralGrassmannLM` beats tuned `Chong` by **`49.82` Val / `45.50` Test PPL** with `683,210` fewer parameters (`11.92M` vs. `12.61M`), while trailing `TransformerLM` by `26.18` Val / `30.45` Test PPL. Extending the Seed-42 sweep to `LR ∈ {3e-3, 4e-3}` (`patch_c3_lr_bracket.json`) brackets Post-LN `TransformerLM` strictly at `2e-3` (collapsing to `756.40` Val at `3e-3` and `1,384.58` Val at `4e-3`), whereas **both** attention-free models remain stable (`Chong` `289.35 / 295.87`; `Spectral` **`226.72` Val / `235.12` Test PPL** at `4e-3`, noting high-LR survival reflects attention-free layers vs. Post-LN attention, and a Pre-LN Transformer may remain stable higher)—while holding strictly flat $\mathcal{O}(1)$ steady-state decoding VRAM (`54.1 MiB` after 32-token warmup vs. `229.2 MiB` for `torch.cat` KV-cached `TransformerLM` after $L=4096$ prefill; all CUDA memory figures are binary MiB = bytes/$1024^2$).
* **`Chong BF16` Stability Check:** At Seed 42 in `BF16` (`LR=1e-3`), `ChongGrassmannLM` trained stably (`464.21` Val / `473.68` Test PPL, `diverged: False`), confirming that collinearity is a single-operator gradient-scaling hazard rather than an end-to-end training crash.

### 2. Component Ablation (3-Seed `LR=5e-4` & Tuned `LR=1e-3, d=0.2` Check)

| Variant | Rotors | Slots | Spectral | 3-Seed `5e-4` Val / Test ($\mu \pm s$) | `s=42` Tuned `1e-3, d=0.2` Val / Test |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`M0_Full`** | Yes | 8 | Yes | **`441.61 ± 6.09`** / **`469.60 ± 9.09`** | `344.16` / `358.66` *(3-seed: `339.61` / `355.27`)* |
| **`M1_NoRotors`** | No | 8 | Yes | `452.56 ± 2.86` / `478.42 ± 6.97` | `349.41` / `365.98` |
| **`M3_NoSpectral`** | Yes | 8 | No | `454.12 ± 1.64` / `482.63 ± 4.08` | `339.95` / `360.69` |
| **`M2_SingleSlot`** | Yes | 1 | Yes | `455.17 ± 4.73` / `483.19 ± 7.01` | **`335.41`** / **`348.59`** |
| **`M5_NoRot_NoSpc`** | No | 8 | No | `455.49 ± 2.59` / `482.39 ± 2.54` | `340.41` / `357.09` |

* At `LR=5e-4` ($N=3$), `M0_Full` beats every ablated seed on Val PPL (zero inversions; Test overlaps within $1\sigma$). At tuned `LR=1e-3, d=0.2` (`s=42`, `L=128`), removing rotors (`M1`) remains worst, Tikhonov $P_\gamma$ is neutral on clean `FP32` PPL (serving collinearity conditioning), and `J=1` slightly edges `J=8` on short `L=128` contexts.

### 3. Clean 3-Seed Associative Recall Diagnostic (`mqar_clean.json`, 50 Epochs, $N=3$, $r=16$, $6.25\%$ Random Chance)

| Model (`2` Layers, $d=128$) | MQAR `L=64` Acc ($\mu \pm s$) | MQAR `L=256` Acc ($\mu \pm s$) | `L=256` Mean CE |
| :--- | :---: | :---: | :---: |
| **`TransformerLM`** | **`99.83 ± 0.29%`** | **`75.75 ± 28.63%`** | `1.2636` |
| **`Spectral_r16_Chrono`** (`k=3`) | `52.25 ± 23.38%` | `62.92 ± 28.98%` | `2.0007` |
| **`Spectral_GlobalOnly_r16_Chrono`** (`k=1`) | `53.92 ± 26.71%` | `59.17 ± 35.38%` | **`0.8796`** |

* Wide $N=3$ seed variance ($\sigma = 23\text{–}35$ pp) motivates improved multi-timescale gate initialization (Tallec & Ollivier, 2018) or sparse hybrid attention anchors in follow-on work. *(Our simplified scalar-gate `SimpleGLA` lacks ICML 2024 GroupNorm/vector gating and is omitted from recall claims.)*

### 4. Collinearity Stress Test & Verified `step()` Decode Telemetry (RTX 4050)
* **Single-Operator Collinearity Probe (`eps_clamp = 1e-5`):** As two unit vectors approach collinearity ($\theta \to 10^{-6}\text{ rad}$), analytic/`FP64` $\kappa_{\mathrm{sub}}(G) = 4.00 \times 10^{12}$ and Chong's wedge gradient grows as $\mathcal{O}(1/\theta)$ to **`56,172.90`** in `FP32` (`BF16`/`FP16` quantize $v = u$ at $\theta \le 10^{-4}$). With `FP32` solves, Tikhonov $P_\gamma(S)$ bounds $\kappa_{\mathrm{sub}}(G + \gamma I) \le 1 + 2/\gamma$ (`5.0` at $\gamma=0.5$; `101.0` at $\gamma=0.02$) and yields empirically flat probe gradients (`0.2056–0.2060` at $\gamma=0.5$; `0.2754–0.2759` at $\gamma=0.02$).
* **Non-Spilling Train/Prefill (`B=4`) & Verified `step()` Decode (`B=1`, `step_decode_verified.json`):** At $L=1024, B=4$, `Spectral Fast` (`FP32`: `18,530 tok/s`, `2,631.4 MiB`) outperforms `Chong` (`11,880 tok/s`, `3,473.0 MiB`), while SDPA `TransformerLM` remains faster (`31,028 tok/s` `FP32`, `69,815 tok/s` `BF16`). In verified 5-repeat `B=1` autoregressive `step()` decoding across $L = 128 \to 4096$ (Transformer $L$-token prefill vs. `Spectral`'s 32-token steady-state warmup), `Spectral_step_FP32` holds a strictly flat **`54.1 MiB`** steady-state VRAM (`41.2–41.7 tok/s`, `~24 ms/tok` — **`5.2×–12×` slower** than `TransformerLM` due to un-fused per-token solve dispatches, demonstrating a bounded-memory advantage rather than an eager throughput advantage), whereas `torch.cat` KV-cached `Transformer_KV_step_FP32` grows **`3.45×` from `66.5` to `229.2 MiB`** (`4.24×` Spectral; an analytic estimate for a preallocated static KV cache peaks near `~113.0 MiB`) and slows monotonically **`2.30×`** (`496.0 → 215.3 tok/s`).

---

## Summary Cheat Sheet

| Mathematical Concept | 2nd-Year Linear Algebra / Calculus Grounding | Why It Matters for AI Systems |
| :--- | :--- | :--- |
| **Ambient PSD Cone** | $\mathrm{Sym}_r^+(\mathbb{R}) = \{S \in \mathbb{R}^{r \times r} \mid S = S^\top, \, x^\top S x \ge 0\}$ | Convex space: additions and decaying averages never tunnel off into invalid states. |
| **Tikhonov Operator** | $P_\gamma(S) = S(S + \gamma I)^{-1} = Q \mathrm{diag}\left(\frac{\lambda_i}{\lambda_i + \gamma}\right) Q^\top$ | Smooth Ridge filter: soft-caps dominant features at $1.0$, contracts condition number, eliminates division-by-zero. |
| **Push-Through Identity** | $Z Z^\top(Z Z^\top + \gamma I)^{-1} = Z(Z^\top Z + \gamma I)^{-1} Z^\top$ | Dual kernel trick: solves a $3 \times 3$ Gram system instead of $8 \times 8$ (`~2.5×` fewer FLOPs vs. `solve`, `~4.0×` vs. `inv`; $\kappa \le 3001$). |
| **Cayley Rotors** | $R = (I - A)^{-1}(I + A) \in \mathrm{SO}(r)$ for $A^\top = -A$ | Multi-dimensional lag rotations: preserves token norms & trace ($\le 3$) while breaking local permutation invariance ("dog bites man" $\neq$ "man bites dog"). |
| **`vech_iso`** | Half-vectorization with $\sqrt{2}$ off-diagonal scaling | Preserves Frobenius trace inner product: $\langle \mathrm{vech}_{\text{iso}}(A), \mathrm{vech}_{\text{iso}}(B) \rangle = \mathrm{Tr}(A B)$. |
| **Parallel Prefix Scan** | Associative affine-pair scan, $\mathcal{O}(\log L)$ depth | Enables parallel GPU training; collapses to `18.0 KiB` $\mathcal{O}(1)$ persistent state during decoding. |

---

## Act 8: Worked Small-Matrix Examples (What the Functions Actually Compute)

To make the code in `spectral_grassmann/` concrete, below are four hand-verifiable examples using small matrices and scalars.

### 1. Cayley Rotor (`build_cumulative_rotors` in `rotors.py`)
Take a $2 \times 2$ skew-symmetric matrix $A$ ($A^\top = -A$) with a single free parameter $0.5$:

$$
A = \begin{bmatrix} 0 & 0.5 \\ -0.5 & 0 \end{bmatrix}, \quad I_2 - A = \begin{bmatrix} 1 & -0.5 \\ 0.5 & 1 \end{bmatrix}, \quad I_2 + A = \begin{bmatrix} 1 & 0.5 \\ -0.5 & 1 \end{bmatrix}
$$

Solving $(I_2 - A) R = (I_2 + A)$ gives:

$$
(I_2 - A)^{-1} = \frac{1}{1.25} \begin{bmatrix} 1 & 0.5 \\ -0.5 & 1 \end{bmatrix} \implies R = (I_2 - A)^{-1}(I_2 + A) = \begin{bmatrix} 0.6 & 0.8 \\ -0.8 & 0.6 \end{bmatrix}
$$

Notice the exact **3-4-5 Pythagorean rotation**: $0.6^2 + (-0.8)^2 = 1.0$, $\det(R) = 0.36 + 0.64 = +1$, and $R^\top R = I_2$. Any token vector $z$ multiplied by $R$ keeps its exact length while encoding sequence order.

### 2. Push-Through Gram Identity (`tikhonov_push_through` in `projectors.py`)
Suppose $k=2$ consecutive tokens in $\mathbb{R}^3$ are nearly collinear:

$$
Z = \begin{bmatrix} 1 & 1 \\ 0 & 0.01 \\ 0 & 0 \end{bmatrix}, \quad \gamma = 0.1
$$

Instead of inverting the $3 \times 3$ matrix $Z Z^\top + \gamma I_3$, `tikhonov_push_through` forms the smaller $2 \times 2$ dual Gram matrix:

$$
G = Z^\top Z + \gamma I_2 = \begin{bmatrix} 1.1 & 1.0 \\ 1.0 & 1.1001 \end{bmatrix}, \quad \det(G) = 1.1(1.1001) - 1.0 = 0.21011
$$

Solving $G U = Z^\top$ and multiplying $P_\gamma = Z U$:

$$
G^{-1} \approx \begin{bmatrix} 5.2358 & -4.7594 \\ -4.7594 & 5.2354 \end{bmatrix} \implies P_\gamma = Z G^{-1} Z^\top \approx \begin{bmatrix} 0.9524 & 0.0048 & 0 \\ 0.0048 & 0.0005 & 0 \\ 0 & 0 & 0 \end{bmatrix}
$$

Even though the two columns of $Z$ are nearly identical ($\theta \approx 0.01\text{ rad}$), $G$ is well-conditioned ($\kappa \approx 21$), $P_\gamma$ stays bounded in $[0, I_3)$, and direct primal evaluation $Z Z^\top (Z Z^\top + 0.1 I_3)^{-1}$ agrees to machine precision ($\max |P_{\mathrm{dual}} - P_{\mathrm{primal}}| = 2.22 \times 10^{-16}$ in `FP64`).

### 3. Isometric Half-Vectorization (`vech_iso`)
For a $2 \times 2$ symmetric matrix $A = \begin{bmatrix} 2 & 3 \\ 3 & 5 \end{bmatrix}$:

$$
\Vert A\Vert_F^2 = 2^2 + 3^2 + 3^2 + 5^2 = 47
$$

$$
\mathrm{vech}_{\text{iso}}(A) = [2, \; 3\sqrt{2}, \; 5]^\top \implies \Vert\mathrm{vech}_{\text{iso}}(A)\Vert_2^2 = 2^2 + (3\sqrt{2})^2 + 5^2 = 4 + 18 + 25 = 47 = \Vert A\Vert_F^2
$$

### 4. Associative Affine Scan (`associative_affine_scan` in `projectors.py`)
Consider a 3-step scalar recurrence $S_t = a_t S_{t-1} + B_t$ starting from $S_0 = 0$ with $(a_1, B_1) = (0.5, 2)$, $(a_2, B_2) = (0.8, 3)$, $(a_3, B_3) = (0.9, 1)$:
* **Sequential evaluation:** $S_1 = 2$, $S_2 = 0.8(2) + 3 = 4.6$, $S_3 = 0.9(4.6) + 1 = \mathbf{5.14}$.
* **Associative pair composition** $(a_2, B_2) \circ (a_1, B_1) = (a_2 a_1,\, a_2 B_1 + B_2)$:
  1. Combine steps 2 and 3 in parallel first: $(0.9, 1) \circ (0.8, 3) = (0.72,\, 0.9 \cdot 3 + 1) = (0.72,\, 3.7)$.
  2. Compose with step 1: $(0.72, 3.7) \circ (0.5, 2) = (0.36,\, 0.72 \cdot 2 + 3.7) = (0.36,\, \mathbf{5.14})$.

Both groupings yield the exact same state $S_3 = 5.14$, illustrating how the parallel prefix scan regroups affine transitions across time without changing the mathematical result.

---

## Prior Work & Attribution

The contribution of `SpectralGrassmannLM` is not any individual primitive below, but their integration into a single attention-free layer and controlled empirical evaluation at 12M parameters. Note also that Paper 1's symmetric PSD scatter state ($S_t = \sum w_i z_i z_i^\top$) trades the unrestricted directional key–value associations of general fast-weight linear attention ($M_t = \sum v_i k_i^\top$) for a structured symmetric spectral state:
* **Grassmann / Plücker Flows:** Chong (2025), *Attention Is Not What You Need: Grassmann Flows as an Attention-Free Alternative for Sequence Modeling* ([`arXiv:2512.19428`](https://arxiv.org/abs/2512.19428)).
* **Cayley $\mathrm{SO}(r)$ Parameterization:** Helfrich, Willmott, & Ye (2018), *Orthogonal Recurrent Neural Networks with Scaled Cayley Transform* (`ICML`).
* **Gated Multi-Slot Memory:** Zhang et al. (2024), *Gated Slot Attention for Efficient Linear-Time Sequence Modeling* (`NeurIPS`).
* **Linear Attention & Fast Weights:** Schlag et al. (2021, `ICML`); Yang et al. (2024, `ICML`, *Gated Linear Attention*).
* **Numerical Linear Algebra & Associative Scans:** Tikhonov & Arsenin (1977), *Solutions of Ill-Posed Problems*; Woodbury (1950), *Inverting Modified Matrices*; Blelloch (1990), *Prefix Sums and Their Applications*.
* **Gate Initialization:** Tallec & Ollivier (2018), *Can Recurrent Neural Networks Warp Time?* (`ICLR`, Chrono-Init).
* **Applied PyTorch & L2 / Ridge Intuition:** Howard & Gugger (2020), *Deep Learning for Coders with fastai and PyTorch* ([course.fast.ai](https://course.fast.ai)).
