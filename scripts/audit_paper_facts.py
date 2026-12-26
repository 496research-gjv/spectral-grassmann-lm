"""
Deterministic Paper-to-Code & Paper-to-Primer Fact Auditor (Gate B+).

Goes beyond literal manifest matching (verify_claims.py) by checking:
  1. Derived ratios, deltas, and MiB/MB unit consistency from raw JSON logs.
  2. Code-to-paper invariants against spectral_grassmann/ and scripts/.
  3. Reference hygiene (zero uncited orphan references in Paper 1).
  4. Cross-file consistency between Paper 1 (.tex) and docs/MATH_PRIMER_*.md.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_json(path: Path) -> dict:
    return json.loads(_read(path))


def audit_all(root: Path) -> tuple[int, list[str]]:
    checks = 0
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(msg)

    tex_path = root / "paper_systems" / "01_grassmann_autopsy_and_stabilization.tex"
    chong_primer_path = root / "docs" / "MATH_PRIMER_CHONG_2025.md"
    spec_primer_path = root / "docs" / "MATH_PRIMER_SPECTRAL_GRASSMANN_LM.md"
    layers_path = root / "spectral_grassmann" / "layers.py"
    rotors_path = root / "spectral_grassmann" / "rotors.py"
    suite_path = root / "scripts" / "run_paper1_clean_suite.py"
    smoke_path = root / "scripts" / "smoke_and_time_fixes.py"

    tex = _read(tex_path)
    chong_primer = _read(chong_primer_path)
    spec_primer = _read(spec_primer_path)
    layers_src = _read(layers_path)
    rotors_src = _read(rotors_path)
    suite_src = _read(suite_path)
    smoke_src = _read(smoke_path)

    # ------------------------------------------------------------------
    # 1. Derived Ratios, Deltas, and MiB Unit Consistency from Raw JSONs
    # ------------------------------------------------------------------
    c2 = _load_json(root / "logs" / "paper1_clean" / "patch_c2_dropout_lr.json")
    step = _load_json(root / "logs" / "paper1_clean" / "step_decode_verified.json")
    sys_dec = _load_json(root / "logs" / "paper1_clean" / "systems_decode_clean.json")

    chong_test = c2["multiseed_wired"]["ChongGrassmannLM"]["summary"]["test_ppl_mean"]
    spec_test = c2["spectral_lr2e3_multiseed"]["summary"]["test_ppl_mean"]
    tf_test = c2["multiseed_wired"]["TransformerLM"]["summary"]["test_ppl_mean"]
    delta_cs = round(chong_test - spec_test, 2)
    delta_st = round(spec_test - tf_test, 2)
    check(f"{delta_cs:.2f}" in tex, f"[RATIO] Chong-Spectral test delta {delta_cs:.2f} missing from Paper 1")
    check(f"{delta_st:.2f}" in tex, f"[RATIO] Spectral-Transformer test delta {delta_st:.2f} missing from Paper 1")

    # Step decode ratios & binary MiB arithmetic
    tf_128_mem = step["Transformer_KV_step_FP32"]["128"]["peak_alloc_mb"]
    tf_4096_mem = step["Transformer_KV_step_FP32"]["4096"]["peak_alloc_mb"]
    sp_4096_mem = step["Spectral_step_FP32"]["4096"]["peak_alloc_mb"]
    tf_128_tps = step["Transformer_KV_step_FP32"]["128"]["decode_tok_s"]
    tf_4096_tps = step["Transformer_KV_step_FP32"]["4096"]["decode_tok_s"]

    self_growth = round(tf_4096_mem / tf_128_mem, 2)
    cross_ratio = round(tf_4096_mem / sp_4096_mem, 2)
    slowdown = round(tf_128_tps / tf_4096_tps, 2)
    meas_delta_mib = round(tf_4096_mem - tf_128_mem, 1)
    analytic_kv_delta_mib = round((6 * 2 * 4096 * 256 * 4 - 6 * 2 * 128 * 256 * 4) / (1024 ** 2), 1)
    static_peak_mib = round(tf_128_mem + analytic_kv_delta_mib, 1)

    check(f"{self_growth:.2f}\\times" in tex, f"[RATIO] Transformer KV self-growth {self_growth:.2f}x missing from Paper 1")
    check(f"{cross_ratio:.2f}\\times" in tex, f"[RATIO] Transformer/Spectral VRAM ratio {cross_ratio:.2f}x missing from Paper 1")
    check(f"{slowdown:.2f}\\times" in tex, f"[RATIO] Transformer decode slowdown {slowdown:.2f}x missing from Paper 1")
    check(f"{meas_delta_mib:.1f}" in tex, f"[UNITS] Measured KV growth {meas_delta_mib:.1f} MiB missing from Paper 1")
    check(f"{analytic_kv_delta_mib:.1f}" in tex, f"[UNITS] Analytic KV growth {analytic_kv_delta_mib:.1f} MiB missing from Paper 1")
    check(f"{static_peak_mib:.1f}" in tex, f"[UNITS] Preallocated static KV peak {static_peak_mib:.1f} MiB missing from Paper 1")
    check("48.8\\,\\text{MB}" not in tex, "[UNITS] Paper 1 still mixes decimal 48.8 MB with binary MiB measurements")

    # Table 5 L=1024 FP32 speedup and VRAM savings
    sp_1024 = sys_dec["train_prefill"]["Spectral_Fast_FP32"]["1024"]
    ch_1024 = sys_dec["train_prefill"]["ChongGrassmannLM_FP32"]["1024"]
    t5_speedup = round(sp_1024["train_tok_s_mean"] / ch_1024["train_tok_s_mean"], 2)
    t5_vram_save = round(ch_1024["peak_alloc_mb"] - sp_1024["peak_alloc_mb"], 1)
    check(f"{t5_speedup:.2f}\\times" in tex, f"[RATIO] Table 5 L=1024 FP32 speedup {t5_speedup:.2f}x missing from Paper 1")
    check(f"{t5_vram_save:.1f}" in tex, f"[RATIO] Table 5 L=1024 FP32 VRAM savings {t5_vram_save:.1f} MB missing from Paper 1")

    # ------------------------------------------------------------------
    # 2. Code-to-Paper Invariants (unconditional: fail if code pattern shifts)
    # ------------------------------------------------------------------
    # 2a. Production skew_params init in layers.py
    check(
        "torch.randn(k - 1, r, r) * 0.05" in layers_src,
        "[CODE-MATH] Expected skew_params randn*0.05 init not found in layers.py — update audit invariant!",
    )
    check(
        "initialized at zero ($S_\\ell = 0" not in tex,
        "[CODE-MATH] Paper 1 falsely claims layers.py skew_params is initialized at zero (actual: randn * 0.05)",
    )
    check(
        "0.05^2" in tex,
        "[CODE-MATH] Paper 1 must disclose layers.py small random init N(0, 0.05^2) for skew_params",
    )

    # 2b. Table 5 n_warmup / n_iters in run_paper1_clean_suite.py
    m_warm = re.search(r"n_warmup\s*=\s*\d+\s+if\s+smoke\s+else\s+(\d+)", suite_src)
    m_iter = re.search(r"n_iters\s*=\s*\d+\s+if\s+smoke\s+else\s+(\d+)", suite_src)
    check(bool(m_warm and m_iter), "[PROTOCOL] Could not parse n_warmup/n_iters in run_paper1_clean_suite.py")
    if m_warm and m_iter:
        nw, ni = m_warm.group(1), m_iter.group(1)
        check(
            f"n_{{\\mathrm{{warmup}}}}={nw}, n_{{\\mathrm{{iters}}}}={ni}" in tex,
            f"[PROTOCOL] Paper 1 Table 5 warmup/iters must match run_paper1_clean_suite.py ({nw}, {ni})",
        )

    # 2c. SimpleGLA MQAR did NOT run Chrono-Init in mqar_clean.json
    check(
        "10.42\\% at $L=256$ even with Chrono-Init" not in tex,
        "[PROTOCOL] Paper 1 falsely claims mqar_clean.json SimpleGLA used Chrono-Init",
    )

    # 2d. smoke_and_time_fixes.py uses 1024**2 (MiB)
    check(
        ("1024 ** 2" in smoke_src or "1024**2" in smoke_src) and ("MiB" in tex),
        "[UNITS] smoke_and_time_fixes.py reports binary MiB (bytes/1024^2); Paper 1 must disclose MiB units",
    )

    # 2e. Cayley convention in rotors.py vs primers
    check(
        "torch.linalg.solve(I - A, I + A)" in rotors_src,
        "[CODE-MATH] Expected solve(I - A, I + A) not found in rotors.py — update audit invariant!",
    )
    check(
        "torch.linalg.solve(I + Omega, I - Omega)" not in spec_primer,
        "[CODE-MATH] MATH_PRIMER_SPECTRAL_GRASSMANN_LM.md uses inverted Cayley solve(I+Omega, I-Omega) vs rotors.py",
    )
    check(
        "torch.linalg.solve(I - A, I + A)" in spec_primer,
        "[CODE-MATH] MATH_PRIMER_SPECTRAL_GRASSMANN_LM.md must match rotors.py solve(I - A, I + A)",
    )

    # ------------------------------------------------------------------
    # 3. Citation & Reference Hygiene (Zero Orphans + Proximity Check)
    # ------------------------------------------------------------------
    ref_split = tex.split(r"\section*{References}")
    check(len(ref_split) == 2, "[CITATIONS] Could not locate \\section*{References} in Paper 1")
    if len(ref_split) == 2:
        body, refs = ref_split
        ref_items = re.findall(r"\\item\s+([A-Za-z\-']+).*?\((\d{4})\)", refs)
        check(len(ref_items) >= 15, f"[CITATIONS] Expected >=15 reference items, parsed {len(ref_items)}")
        for surname, year in ref_items:
            pat = re.compile(rf"{re.escape(surname)}.{{0,80}}{re.escape(year)}", re.DOTALL)
            check(bool(pat.search(body)), f"[CITATIONS] Orphan reference in Paper 1: {surname} ({year}) not cited inline")

    # ------------------------------------------------------------------
    # 4. Cross-File Paper-to-Primer Consistency Guard (Denylist + Table Numbers)
    # ------------------------------------------------------------------
    forbidden_chong = [
        ("undirected 2D Plücker wedge", "Chong primer calls Plücker wedge undirected"),
        ("Commutative / order-blind", "Chong primer calls Chong order-blind"),
        ("Incompatible (O(L) depth)", "Chong primer claims O(L) depth"),
        ("Unbounded buffer / unstable", "Chong primer claims unbounded buffer"),
        ("pending completion on RunPod", "Chong primer has stale RunPod pending text"),
        ("all three core models peaked at `lr=2e-3`", "Chong primer falsely claims Chong/Spectral peaked at 2e-3"),
    ]
    for pat, desc in forbidden_chong:
        check(pat not in chong_primer, f"[PRIMER-SYNC] {desc} in MATH_PRIMER_CHONG_2025.md")

    forbidden_spec = [
        ("159.8 MB", "Spectral primer retains stale 159.8 MB decode VRAM"),
        ("(1 - \\alpha_t) z_t z_t", "Spectral primer uses wrong (1-alpha_t) instead of softmax routing pi_{t,j}"),
        ("Q_\\Delta = \\prod_{i=1}^\\Delta R_i", "Spectral primer misdescribes cumulative rotor indexing"),
    ]
    for pat, desc in forbidden_spec:
        check(pat not in spec_primer, f"[PRIMER-SYNC] {desc} in MATH_PRIMER_SPECTRAL_GRASSMANN_LM.md")

    # Cross-check key Table 1 test PPLs appear in both primers
    for primer_name, primer_txt in [("MATH_PRIMER_CHONG_2025.md", chong_primer), ("MATH_PRIMER_SPECTRAL_GRASSMANN_LM.md", spec_primer)]:
        for label, val in [("Chong", chong_test), ("Spectral", spec_test), ("Transformer", tf_test)]:
            check(f"{val:.2f}" in primer_txt, f"[PRIMER-SYNC] {label} Test PPL {val:.2f} missing from {primer_name}")

    # ------------------------------------------------------------------
    # 5. Verbatim Margin Overflow Guard (<= 82 chars inside \begin{verbatim})
    # ------------------------------------------------------------------
    in_verb = False
    overflow_lines = []
    for lineno, line in enumerate(tex.splitlines(), 1):
        if r"\begin{verbatim}" in line:
            in_verb = True
            continue
        if r"\end{verbatim}" in line:
            in_verb = False
            continue
        if in_verb and len(line) > 82:
            overflow_lines.append(f"L{lineno} ({len(line)} chars)")
    check(
        not overflow_lines,
        f"[LAYOUT] Verbatim lines exceed 82-char right margin in Paper 1: {', '.join(overflow_lines)}",
    )

    # Check compiled pdflatex log (if present) for clean build + Overfull \hbox > 5.0pt
    tex_log_path = root / "paper_systems" / "01_grassmann_autopsy_and_stabilization.log"
    if tex_log_path.exists():
        tex_log = tex_log_path.read_text(encoding="utf-8", errors="ignore")
        check(
            "Output written on" in tex_log and "Fatal error" not in tex_log,
            "[LAYOUT] pdflatex log indicates failed/aborted build (missing 'Output written on' or contains 'Fatal error')",
        )
        bad_hboxes = []
        for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)[^\n]*", tex_log):
            pts = float(m.group(1))
            if pts > 5.0:
                bad_hboxes.append(f"{pts:.1f}pt ({m.group(0).strip()})")
        check(
            not bad_hboxes,
            f"[LAYOUT] pdflatex Overfull \\hbox > 5pt in Paper 1: {'; '.join(bad_hboxes)}",
        )

    return checks, failures


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    total, failures = audit_all(root)
    if failures:
        print(f"FAIL: {len(failures)}/{total} deterministic fact checks failed:")
        for msg in failures:
            print(f"  - {msg}")
        return 1
    print(f"PASS: All {total} deterministic paper/code/primer fact checks verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
