# Experimental & Publication Guardrails (Pre-Run & Pre-Audit Gate)

This document defines mandatory engineering, statistical, and systems-fairness gates for all experiments and manuscripts in the `spectral-grassmann-lm` repository. No benchmark suite is considered paper-ready—and no paid frontier audit (`scripts/frontier_audit.py --mode peer-review`) is invoked—until every applicable gate passes.

---

## Gate 1: Experimental Design & Baseline Sanity (Before Running GPU Sweeps)
1. **Equal Hyperparameter Tuning Budget:** Never compare models under a single un-tuned `(LR, dropout, weight_decay, warmup)` tuple where baselines peak early and overfit. Run at least a minimal matched grid per model (or use standard tuned recipes) and report the selection rule.
2. **Synthetic Task Sanity Check:** On diagnostic tasks (e.g., 3-pair MQAR, associative recall), verify that the global-attention Transformer baseline reaches near-ceiling accuracy (`> 90%`) before comparing architectures. Anomalous baseline failure (`~35%`) indicates a broken training/masking/LR setup, not architectural superiority.
3. **Matched `O(1)`-State Comparators:** Any sequence architecture claiming linear-time / constant-memory advantages must be benchmarked against relevant `O(1)`-state peers (e.g., Mamba / Mamba-2, Gated Linear Attention, Gated Slot Attention) using **real compiled/fused kernels** (`mamba_ssm`, Triton/CUDA) whenever claiming VRAM or wall-clock speedups. Pure-PyTorch fallbacks may be compared on accuracy only, never VRAM or throughput.
4. **Effective Multi-Layer Receptive Field Accounting:** Never claim a stacked $N$-layer model is "blind beyond local offset $W$" without accounting for depth ($N \times (k-1) \cdot \max(W)$). To isolate global slots, either test lags strictly beyond the full stacked local receptive field or explicitly ablate the local path.

## Gate 2: Statistical Hygiene (During & After Runs)
1. **Strict Protocol Matching:** Every row in a comparative multi-seed table must share identical `batch_size`, `epochs`/`tokens`, `sequence_length`, optimizer, scheduler, checkpoint-selection rule, and model variant (e.g., `use_final_ln`). Never stitch `B=16` or `M0` runs into `B=32` tables.
2. **Minimum Multi-Seed Coverage:** Report $N \ge 3$ seeds (mean $\pm$ sample std with $N-1$ denominator) for all headline benchmarks and key ablation contrasts. Do not treat single-seed differences within 1–2$\sigma$ as proof of architectural necessity.
3. **Factorial Contrasts & Interactions:** When reporting a $2^k$ factorial ablation, log **all** metrics (both Val and Test) for all $2^k$ cells, compute all main effects and interaction contrasts, and evaluate uncertainty using the general contrast standard error $\mathrm{SE}(\hat{C}) = \sqrt{\mathbf{c}^\top \hat{\Sigma} \mathbf{c}}$ (specifying contrast coding and seed/pairing structure, rather than per-run $\sigma$).
4. **Best-Val Checkpoint Bias Disclosure:** State checkpoint-selection rules explicitly, and always evaluate held-out test metrics from the exact selected checkpoint without post-hoc cherry-picking.

## Gate 3: Mathematical & Numerical Precision
1. **Exact Scope of Bounds:** Distinguish positive-definite subspace contraction from full-space rank-deficient operators ($\kappa(P_\gamma(S)) = \infty$ when $k < r$). Note that $ZZ^\top$ and $Z^\top Z$ share identical nonzero eigenvalues, while Primal $ZZ^\top + \gamma I_r$ and Dual $Z^\top Z + \gamma I_k$ share the identical worst-case conditioning upper bound $1 + \|Z\|_2^2/\gamma$ (the dual solve is slightly tighter whenever $\sigma_{\min}(Z) > 0$); push-through's primary win is reducing solve dimension and FLOPs, not qualitatively different conditioning.
2. **Normalize & Disclose Precision Boundaries:** Never label a column `BF16` or `FP16` without disclosing whether internal solves (`linalg.solve`, scans) cast to `FP32`. When comparing gradients across different codomains (e.g., $\mathbb{R}^{28}$ vs. $\mathbb{R}^{8\times 8}$), compare scaling in $\theta$ rather than raw gradient magnitudes.
3. **Report Learned Parameters:** Whenever a bound depends on a learnable parameter ($\gamma$, $\alpha$) or input norm ($\|Z\|_2$), state whether $z_t$ is normalized and report the actual learned parameter distribution at convergence.

## Gate 4: Hardware & Systems Fairness
1. **Zero Host-RAM Spill (WDDM Guard):** Assert `torch.cuda.max_memory_reserved() / 1024**2 < total_device_vram_mib` as a preliminary sanity check alongside device-level dedicated/shared GPU memory telemetry where available; reject runs with observed host-memory spill or paging (and disclose if OS-level WDDM paging cannot be directly measured).
2. **Matched Precision & Checkpointing:** Compare `FP32` vs. `FP32` and `BF16` vs. `BF16` (with native SDPA/FlashAttention for Transformers). Never bold checkpointed VRAM against uncheckpointed baselines.
3. **Separate Training, Prefill, and Decode:** Label parallel forward latency (`fwd_ms`) as **Prefill / Forward Throughput**, and measure **actual autoregressive `step()` decode latency and memory** at multiple lengths $L$ alongside analytical KV-cache extrapolations (including GQA/MQA baselines in matched precision). Explicitly disclose whether recurrent baselines used fixed-length steady-state warmup vs. full $L$-token prefill, and whether Transformer KV-cache baselines append via `torch.cat` vs. a preallocated static buffer.

## Gate 5: Manuscript & Pre-Audit Checklist (Before Calling Anthropic)
1. **Related Work Completeness:** Every baseline family in `\section*{References}` must be cited and positioned in a dedicated Related Work section.
2. **No Contradictory Rhetoric:** Do not claim "training collapse/divergence" for a baseline unless an actual training divergence curve is shown under that precision.
3. **Provenance & Manifest Sync:** Every number in every table must trace to a committed JSON log, pass `python scripts/verify_claims.py` and `pytest`, and clear an internal adversarial audit before calling `frontier_audit.py --mode peer-review`.

---

## Gate 6: Runtime Estimation & Execution Discipline (Operational)
1. **Measure Before Estimating:** Never extrapolate runtimes linearly across batch sizes or sequence lengths without timing at least 1 epoch (or 10 batches) at the exact target `(batch_size, seq_len)` on the target GPU.
2. **Per-Epoch / Per-Seed Logging:** Every training loop must print progress at every seed and epoch (or every 10 epochs on fast synthetic runs) with `flush=True` so a job never appears hung.
3. **Run Long Local Jobs in User PowerShell:** Long local GPU sweeps (>10–15 minutes) should be launched directly in the user's PowerShell terminal (with `keep_awake.ps1` engaged) rather than polled repeatedly through agent turns, avoiding wasted tokens on status checks.

---

## Gate 7: Mandatory Pre-Pod & Pre-Report Audit Protocol (Gates A–C)
Added after Paper 1's post-run audit caught three script/reporting defects (`dropout=0.0` silently ignored by `TransformerLM`/`ChongGrassmannLM`, dead loop variable `L` in `step()` decode, and a `3.50×` vs. `4.31×` ratio typo in the Abstract):

1. **Gate A — Pre-Pod Script Audit (Mandatory BEFORE any RunPod command is issued):**
   - Audit the exact runner script (`scripts/run_*.py`) and execute local `pytest` / `--smoke` assertions proving:
     - Every swept hyperparameter (`lr`, `dropout`, `L`, `chrono_init`) is traced to its intended execution path and verified via the appropriate observable (model outputs, gradients, optimizer updates, recurrent state dimensions, or benchmark metrics—no silent dead kwargs or unused loop variables).
     - Every baseline matches its cited algorithm—or is explicitly named `Simple*` *before* spending GPU time.
     - `--calibrate` (1-epoch wall-clock + dollar cost projection) and atomic per-run JSON checkpointing + resume work cleanly locally (`exit 0`).
2. **Gate B — Pre-Report Deterministic & Independent Adversarial Audit (Mandatory BEFORE calling any `.tex` or primer "done" or "locked"):**
   - **B1 (Deterministic Automation):** Run `python -m pytest tests/` — confirming both `scripts/verify_claims.py` (exact JSON-to-TeX manifest) and `scripts/audit_paper_facts.py` (derived ratios, MiB/MB unit consistency, code-to-paper invariants, zero orphan references, paper-to-primer sync, 82-char verbatim margin guard, and compiled `pdflatex` log verification requiring `Output written on`, zero `Fatal error`, and zero `Overfull \hbox > 5pt`) pass `100%`.
   - **B2 (Zero Self-Review Rule):** Never self-review your own post-edit commits. Every commit modifying a manuscript or primer **must** be audited by a fresh, independent adversarial `research` subagent against raw JSONs, `spectral_grassmann/` code, and `scripts/` runners, returning **0 CRITICAL** findings on that exact HEAD commit before the manuscript is declared locked.
3. **Gate C — Scope-Bounded Frontier Factual Red-Team (Not a Venue Score):**
   - Invoke `scripts/frontier_audit.py --mode peer-review` **only after** Gates A, B1, and B2 pass—never spend API tokens to catch typos, dead loop variables, code-to-math drift, or broken manifests.
   - Gate C is strictly a **scope-bounded factual red-team** (`FACTUAL PASS / FACTUAL FAIL` on objective arithmetic, statistical, causal, math, and code-to-text defects). Never use 1–10 venue scorecards or Accept/Reject role-play: AI referees are trained to generate infinite scope-creep ("add 10× scale / 5 more baselines / 5 more seeds") that does not converge for independent research.
4. **Hard Ship Criterion (Stopping Rule for Papers 1–3):**
   - A manuscript is **ship-ready** as soon as: (a) all applicable Gates 1–6 and Gate A are satisfied, (b) Gate B1 (`verify_claims.py` + `audit_paper_facts.py` + `pytest`) passes `100%` on the release commit, (c) Gate B2 (read-only independent adversarial subagent on the exact frozen HEAD SHA) returns `0` unresolved Critical/High defects, and (d) every scope boundary is explicitly disclosed in Limitations. Do not run unbounded GPU/API loops chasing an AI referee's subjective prestige score.


