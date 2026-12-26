# SpectralGrassmannLM

[![DOI](https://zenodo.org/badge/github/1512706273.svg)](https://doi.org/10.5281/zenodo.25661537)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Human-AI Research Methodology: Documented](https://img.shields.io/badge/Human--AI%20Research%20Methodology-Documented-blue.svg)](#research-methodology--ai-transparency)

**Paper 1 (12M Stabilization & Systems Feasibility Study):** *Stabilizing Grassmann-Inspired Sequence Models with Regularized Covariance Operators, Cayley Rotations, and Multi-Slot Memory* ([PDF](paper_systems/01_grassmann_autopsy_and_stabilization.pdf) | [LaTeX](paper_systems/01_grassmann_autopsy_and_stabilization.tex))  
**Pedagogical Math Primers:** [Chong (2025) Autopsy Primer](docs/MATH_PRIMER_CHONG_2025.md) | [SpectralGrassmannLM Primer](docs/MATH_PRIMER_SPECTRAL_GRASSMANN_LM.md)  
**Experimental Guardrails:** [EXPERIMENTAL_GUARDRAILS.md](EXPERIMENTAL_GUARDRAILS.md)  
**Author:** Gregory J. Viviano (December 2026)

---

## Overview

During long-context autoregressive decoding, Transformer inference is often dominated by the memory bandwidth of its growing $\mathcal{O}(L)$ Key-Value (KV) cache. Chong (2025) proposed *Grassmann Flows* (`GrassmannLM`), encoding local token pairs as 2D subspaces on the Grassmann manifold $\mathrm{Gr}(2, r)$ via Plücker coordinates. While Chong's local layer trains stably on fixed windows ($\mathcal{W} \le 16$), attempting to stabilize and extend Plücker subspace representations into a long-range recurrent backbone exposes three design-space hazards:

1. **Collinearity Gradient Amplification (Hazard 1):** Dividing Plücker coordinates by parallelogram area $\|u \wedge v\|_2 = \sin\theta$ drives $\mathcal{O}(1/\theta)$ gradient growth as unit vectors become collinear (capped at $\mathcal{O}(1/\epsilon)$ by clamping, or zeroed under `BF16`/`FP16` quantization at $\theta \le 10^{-4}$).
2. **Word-Order Blindness in Naive Symmetric Extensions (Hazard 2):** Replacing antisymmetric wedges with unweighted outer-product sums $\sum z_t z_t^\top$ makes `"dog bites man"` and `"man bites dog"` identical.
3. **Non-Closure Under Linear Aggregation (Hazard 3):** While vector addition is associative in the ambient exterior-power space, linear EMA combinations leave $\mathrm{Gr}(2, r)$ and would require nonlinear re-projection at every step, breaking $\mathcal{O}(\log L)$ associative parallel scans.

**SpectralGrassmannLM** moves from the curved Grassmannian into the convex **Positive Semi-Definite (PSD) cone** $\mathrm{Sym}_r^+(\mathbb{R})$ (*retaining `Grassmann` in the name strictly to mark lineage from Chong, 2025*). Each layer compresses $h_t \in \mathbb{R}^{256}$ into a unit-normalized $z_t \in \mathbb{R}^8$ feeding two parallel branches:

1. **Tikhonov Spectral Operator:** $P_\gamma(S) = S(S + \gamma I_r)^{-1}$ with $\gamma = \mathrm{softplus}(\theta_\gamma) + 10^{-3} > 10^{-3}$, bounding worst-case solve conditioning $\kappa(Z^\top Z + \gamma I_k) \le 1 + \|Z\|_2^2/\gamma \le 3,001$ on unit-normalized $k=3$ local frames (trained models converge to $\gamma_{\mathrm{loc}} \in [0.44, 1.19]$).
2. **Exact Push-Through Gram Solve:** $Z Z^\top (Z Z^\top + \gamma I_r)^{-1} = Z (Z^\top Z + \gamma I_k)^{-1} Z^\top$, shrinking local solves from $8\times 8$ to $3\times 3$ (`~2.5×` fewer FLOPs vs. primal `solve`, `~4.0×` vs. primal `inv`).
3. **Orthogonal Cayley Lag Rotations ($\mathrm{SO}(8)$):** Distinct learned rotations $Q_0 = I_8, Q_\ell = Q_{\ell-1} R_\ell$ break intrinsic local permutation invariance while preserving token norms ($\|Q_\ell z\|_2 = \|z\|_2$) and local scatter energy ($\mathrm{tr}(Z Z^\top) \le 3$).
4. **Global Multi-Slot Gated EMA Memory ($J=8$):** Associative affine-pair scan $(a_2, B_2) \circ (a_1, B_1) = (a_2 a_1, a_2 B_1 + B_2)$ with readout-only trace normalization ($\mathrm{tr}(\tilde{S}_{t,j}) \le r$) and a strictly constant **`18.0 KiB`** persistent recurrent state across 6 layers in `FP32` (`12.0 KiB` global EMA + `6.0 KiB` 32-token local ring buffer; excluding weights and temporary activations).

---

## Headline Empirical Results (12M Parameters, Wikitext-2 & RTX 4050)

### 1. Matched 3-Seed Wikitext-2 Benchmark (`LR = 2e-3`, 12 Epochs, `FP32`, Wired Dropout)

| Architecture (`6` Layers, $d=256$) | Params (Non-Emb) | 3-Seed Val PPL ($\mu \pm s$) | 3-Seed Test PPL ($\mu \pm s$) | Persistent State (`FP32`) |
| :--- | :---: | :---: | :---: | :---: |
| **`ChongGrassmannLM`** (Reimpl., $d=0.1$) | `12.61M` (`4.79M`) | `314.25 ± 1.90` | `322.00 ± 0.50` | `12.0 KiB` local ring |
| **`SpectralGrassmannLM`** (Ours, $d=0.2$) | `11.92M` (`4.11M`) | **`264.43 ± 4.41`** | **`276.50 ± 3.91`** | **`18.0 KiB`** (`85×` smaller @ $L=128$) |
| **`TransformerLM`** (Post-LN, SDPA, $d=0.1$) | `12.58M` (`4.77M`) | **`238.25 ± 0.76`** | **`246.05 ± 1.83`** | $\mathcal{O}(L)$ KV-cache (`1,536 KiB` @ $L=128$) |
| **`SimpleGLA`** (Unchunked ref., `LR=1e-3`)* | `11.79M` (`3.98M`) | `323.01 ± 5.66` | `337.69 ± 4.61` | `384.0 KiB` (`21.3×` larger than Spectral) |

*\*`SimpleGLA` is a minimal scalar-gate PyTorch reference evaluated at `LR=1e-3` (not tuned at `2e-3`); no quality ranking against reference GLA is implied.*

* **Matched-LR Comparison:** `SpectralGrassmannLM` improves held-out Test PPL over our `ChongGrassmannLM` reimplementation by **`45.50` PPL** (`49.82` Val PPL) with `683,210` fewer parameters (`11.92M` vs. `12.61M`) and non-overlapping per-seed test PPL ranges across the same 3 seeds (`{42, 1337, 2026}`), while trailing Post-LN `TransformerLM` by `30.45` Test PPL.
* **Higher-LR Stability Sweep (Seed 42, `LR ∈ {3e-3, 4e-3}`):** Post-LN `TransformerLM` collapses above `2e-3` (`756.40` Val at `3e-3`; `1,384.58` Val at `4e-3`), whereas **both** attention-free models remain stable (`Chong`: `289.35 / 295.87`; `Spectral`: **`226.72` Val / `235.12` Test PPL** at `4e-3`). High-LR survival reflects attention-free layers vs. Post-LN attention (a Pre-LN Transformer may remain stable higher); multi-seed confirmation at `4e-3` remains open.

### 2. Controlled Collinearity Stress & Measured `step()` Decode (RTX 4050, `6,140.5 MiB` VRAM)

* **Controlled Single-Operator Collinearity Probe (`logs/collinearity_precision_stress.json`):** As $\theta \to 10^{-6}\text{ rad}$ ($\kappa_{\mathrm{sub}}(G) = 4.00 \times 10^{12}$), Chong's Plücker wedge gradient $\|\nabla_u L_{\mathrm{wedge}}\|_2$ grows as $\mathcal{O}(1/\theta)$ to `56,172.90` in `FP32` (and quantizes $v=u$ in `BF16`/`FP16` at $\theta \le 10^{-4}$). With quantized inputs and an `FP32` $3\times 3$ solve, Tikhonov $P_\gamma$ holds $\kappa_{\mathrm{sub}}(G+\gamma I) \le 5.0$ ($\gamma=0.5$) and flat probe gradients $\|\nabla_u L_{\mathrm{spec}}\|_2 \in [0.2056, 0.2060]$ across `FP32`/`BF16`/`FP16` (`0.2059` FP32, `0.2056` BF16, `0.2060` FP16).
* **Training / Prefill (`B=4, L=1,024, FP32`):** `Spectral Fast` (closed-form $3\times 3$ adjugate + vectorized $\mathcal{W}$ gathers) runs **`1.56×` faster** than `Chong` (`18,530` vs. `11,880` tok/s) and saves **`841.6 MiB`** peak VRAM (`2,631.4` vs. `3,473.0 MiB`), while trailing fused SDPA `TransformerLM` (`31,028` tok/s `FP32`; `69,815` tok/s `BF16`).
* **Steady-State `step()` Decode (`B=1, FP32`, `logs/paper1_clean/step_decode_verified.json`):** Reporting `torch.cuda.max_memory_allocated()` peak allocated VRAM (including model weights + runtime activations, after `reset_peak_memory_stats()`): after a 32-token steady-state warmup (where the 32-token ring buffer is full and all state shapes are invariant to $L$), eager `SpectralGrassmannLM` holds a strictly flat **`54.1 MiB`** peak VRAM (`41.2–41.7 tok/s`, `~24 ms/tok`), vs. **`229.2 MiB`** (`4.24×` Spectral; `3.45×` growth from `66.5 MiB`) for `torch.cat` KV-cached `TransformerLM` after an $L=4,096$ prefill (an analytic estimate for a preallocated static KV cache peaks near `~113.0 MiB`). Eager `Spectral` decode latency is `5.2×–12×` slower than `TransformerLM` due to un-fused per-token solve dispatches and is deferred to custom fused kernels in follow-on work.

---

## Quickstart, Artifact Verification & Reproduction

*Tested on Python 3.11+, PyTorch 2.x, CUDA 12.x (6 GB+ GPU for RTX 4050 telemetry; CPU sufficient for unit tests and artifact audits).*

### 1. Installation
```bash
git clone https://github.com/496research-gjv/spectral-grassmann-lm.git
cd spectral-grassmann-lm
pip install -r requirements.txt
pip install -e .
```

### 2. Run Unit Tests & Committed-Artifact Audits
These checks operate at two distinct levels: `pytest tests/` verifies mathematical and implementation invariants (strict causality, $\mathrm{SO}(r)$ Cayley orthogonality, push-through equivalence, parallel-vs.-sequential scan equivalence, and $\mathcal{O}(1)$ `step()` equivalence), while `verify_claims.py` and `audit_paper_facts.py` deterministically audit committed Paper 1 text against committed JSON logs (independent benchmark re-execution is Step 3 below):
```bash
pytest tests/                       # Expected: 12 passed (GPU tests skipped if no CUDA)
python scripts/verify_claims.py     # Expected: PASS (all 11 Paper 1 manifest claims verified)
python scripts/audit_paper_facts.py # Expected: PASS (all deterministic paper/code/primer checks verified)
```

### 3. Reproduce Paper 1 Benchmarks from Scratch
Requires a CUDA GPU (6 GB+ VRAM); Wikitext-2 downloads automatically via Hugging Face `datasets`:
```bash
# Full clean Paper 1 suite (Wikitext-2 tuning, 3-seed, ablations, MQAR, systems telemetry):
python scripts/run_paper1_clean_suite.py

# Wired-dropout LR sweep, upper-LR bracket (3e-3..4e-3), and verified B=1 step() decode:
python scripts/run_paper1_patch.py

# Regenerate Figure 1 (vector architecture diagram):
python scripts/generate_fig1_architecture.py
```

### 4. Minimal Generation API Example
```python
import torch
from spectral_grassmann import SpectralGrassmannLM

model = SpectralGrassmannLM(vocab_sz=30522).eval()
prompt = torch.randint(0, 30522, (1, 16))
output_ids = model.generate(prompt, max_new_tokens=32, temperature=0.8, top_k=50)
```

---

## Telemetry & Artifacts Registry (Paper 1)

The table below maps Paper 1's empirical tables to their committed JSON telemetry artifacts. `claims_manifest.yaml` (`scripts/verify_claims.py`) and `scripts/audit_paper_facts.py` deterministically check internal consistency between Paper 1 and these committed logs; independent reproduction requires re-running the Step 3 benchmark scripts, and all claims are scoped to the specific seeds, precisions, workloads, and hardware recorded in each file.

| Benchmark | Raw Telemetry Artifact | Claim Supported / Measurement Scope |
| :--- | :--- | :--- |
| **Matched 3-Seed Wikitext-2 (`LR=2e-3`)** | [`logs/paper1_clean/patch_c2_dropout_lr.json`](logs/paper1_clean/patch_c2_dropout_lr.json) | Wired-dropout 3-seed Val/Test PPL for `Chong`, `Spectral`, and `TransformerLM` (Table 1). |
| **Upper-LR Stability Bracket (`3e-3..4e-3`)** | [`logs/paper1_clean/patch_c3_lr_bracket.json`](logs/paper1_clean/patch_c3_lr_bracket.json) | Seed-42 upper-LR sweep (`3e-3..4e-3`) for tested `FP32` Post-LN `TransformerLM` vs. `Chong` and `Spectral` (Section 5.2). |
| **Component Ablations (`M0..M5`)** | [`logs/paper1_clean/ablation_3seed_clean.json`](logs/paper1_clean/ablation_3seed_clean.json), [`patch_c1_ablation_tuned.json`](logs/paper1_clean/patch_c1_ablation_tuned.json) | 3-seed `LR=5e-4` and Seed-42 `LR=1e-3, d=0.2` ablations (Table 2). |
| **3-Seed Synthetic MQAR** | [`logs/paper1_clean/mqar_clean.json`](logs/paper1_clean/mqar_clean.json) | Associative recall beyond local windows at `L=64` and `L=256` with Chrono-Init (Table 3). |
| **Mixed-Precision Collinearity Stress** | [`logs/collinearity_precision_stress.json`](logs/collinearity_precision_stress.json) | Single-operator gradient norms & analytic $\kappa_{\mathrm{sub}}$ across `FP32`/`BF16`/`FP16` (Table 4). |
| **Non-Spilling GPU Telemetry (`B=4`)** | [`logs/paper1_clean/systems_decode_clean.json`](logs/paper1_clean/systems_decode_clean.json) | Train/prefill throughput and peak VRAM on RTX 4050 across `L=128..1,024` (Table 5). |
| **Verified `step()` Decode (`B=1`)** | [`logs/paper1_clean/step_decode_verified.json`](logs/paper1_clean/step_decode_verified.json) | Steady-state `54.1 MiB` peak VRAM (32-token warmup) vs. `torch.cat` KV-cached `TransformerLM` up to `L=4,096` (Table 6). |

---

## Research Methodology & AI Transparency

This project was developed through an iterative **Human–AI Systems Architecture** workflow:
* **Conceptual Intuition, Systems Engineering & Verification (Gregory J. Viviano):** Identified the feature-loss bottleneck in Chong's *Grassmann Flows*, proposed rotating higher-dimensional features across sequence offsets, executed all PyTorch training and ablation sweeps, audited all unit tests, and served as final arbiter of all mathematical and empirical claims.
* **Mathematical Formalization & Adversarial Review:** AI assistants (Google Gemini, OpenAI ChatGPT, and Anthropic Claude) assisted with linear-algebra formalization, code-to-paper auditing, and adversarial peer review under the mandatory verification gates documented in [`EXPERIMENTAL_GUARDRAILS.md`](EXPERIMENTAL_GUARDRAILS.md).

---

## Citation

```bibtex
@article{viviano2026spectralgrassmann,
  title={Stabilizing Grassmann-Inspired Sequence Models with Regularized Covariance Operators, Cayley Rotations, and Multi-Slot Memory},
  author={Viviano, Gregory J.},
  journal={Preprint},
  year={2026},
  doi={10.5281/zenodo.25661537},
  url={https://github.com/496research-gjv/spectral-grassmann-lm}
}
```
