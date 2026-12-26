"""
Fast (~2-3 min) PowerShell Smoke, Capability & Exact Timing Probe for Paper 1 Fixes.

Runs 4 checks on your local GPU (minimal thermal wear):
  1. Pre-flight bug assertions (dropout actually active on Chong & Transformer;
     Transformer KV-cache actually grows to exact length L).
  2. Real C5 autoregressive step() decode benchmark across TRUE context lengths
     L in {128, 512, 1024, 2048, 4096} for Spectral, GLA, and Transformer (KV-cache),
     saving verified numbers to logs/paper1_clean/step_decode_verified.json.
  3. 1-epoch Wikitext-2 calibration timer for Transformer, Chong, and Spectral,
     printing exact measured sec/epoch and projected wall-clock hours for C1 & C2.
  4. 10-epoch MQAR L=64 capability smoke comparing Transformer, Spectral_r16_Chrono,
     GLA_Default (alpha_0=0.495), and GLA_Chrono (alpha_0=0.95).

Usage (PowerShell):
  python -u scripts/smoke_and_time_fixes.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from spectral_grassmann.model import ChongGrassmannLM, SpectralGrassmannLM, TransformerLM
from run_paper1_clean_suite import (
    DEVICE,
    GatedLinearAttentionLM,
    LOGS_DIR,
    clear_gpu,
    generate_associative_recall_dataset,
    get_wikitext2,
    set_seed,
)


def check_preflight_assertions() -> None:
    print("\n=== [1/4] PRE-FLIGHT BUG ASSERTIONS ===")
    vocab_sz = 128
    x = torch.randint(0, vocab_sz, (2, 16), device=DEVICE)

    for name, cls in [("ChongGrassmannLM", ChongGrassmannLM), ("TransformerLM", TransformerLM)]:
        set_seed(42)
        m0 = cls(vocab_sz=vocab_sz, d_model=64, n_layers=2, block_sz=32, dropout=0.0).to(DEVICE).train()
        set_seed(42)
        m2 = cls(vocab_sz=vocab_sz, d_model=64, n_layers=2, block_sz=32, dropout=0.2).to(DEVICE).train()
        m2.load_state_dict(m0.state_dict())
        set_seed(123)
        y0 = m0(x)
        set_seed(123)
        y2 = m2(x)
        diff = (y0 - y2).abs().max().item()
        assert diff > 1e-3, f"{name} dropout=0.2 had NO effect (diff={diff})!"
        print(f"  [PASS] {name} dropout active (max |y_d0 - y_d0.2| = {diff:.4f})")

    # Verify TransformerLM KV-cache grows to exact L
    tm = TransformerLM(vocab_sz=vocab_sz, d_model=64, n_layers=2, n_heads=4, block_sz=256).to(DEVICE).eval()
    st = tm.init_state(1, DEVICE, torch.float32)
    tok = torch.randint(0, vocab_sz, (1,), device=DEVICE)
    with torch.no_grad():
        for pos in range(20):
            _, st = tm.step(tok, pos, st)
    assert st[0]["k"].shape[2] == 20, f"Expected KV len 20, got {st[0]['k'].shape[2]}"
    print(f"  [PASS] TransformerLM KV-cache grows linearly (pos=20 -> k.shape={tuple(st[0]['k'].shape)})")
    clear_gpu()


def benchmark_real_step_decode(vocab_sz: int = 30522) -> dict:
    print("\n=== [2/4] REAL C5 AUTOREGRESSIVE STEP() DECODE (TRUE CONTEXT L=128..4096, B=1, 5 REPEATS) ===")
    import numpy as np

    lens = [128, 512, 1024, 2048, 4096]
    n_measure = 32
    n_repeats = 5
    results = {}

    builders = [
        (
            "Spectral_step_FP32",
            lambda: SpectralGrassmannLM(
                vocab_sz=vocab_sz, d_model=256, n_layers=6, r=8, k=3,
                window_offsets=(1, 2, 4, 8, 12, 16), num_slots=8, use_final_ln=False,
            ),
        ),
        (
            "GLA_step_FP32",
            lambda: GatedLinearAttentionLM(vocab_sz=vocab_sz, d_model=256, n_layers=6, n_heads=4, block_sz=4096),
        ),
        (
            "Transformer_KV_step_FP32",
            lambda: TransformerLM(vocab_sz=vocab_sz, d_model=256, n_layers=6, n_heads=4, block_sz=4096),
        ),
    ]

    for name, bfn in builders:
        results[name] = {}
        # Global warmup for this architecture to eliminate first-length CUDA cold-start dip
        clear_gpu()
        mw = bfn().to(DEVICE).eval()
        stw = mw.init_state(1, DEVICE, torch.float32)
        tokw = torch.randint(0, vocab_sz, (1,), device=DEVICE)
        with torch.no_grad():
            for p_i in range(8):
                if name == "Spectral_step_FP32":
                    _, stw = mw.step(tokw.unsqueeze(1), stw)
                else:
                    _, stw = mw.step(tokw, p_i, stw)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        del mw, stw, tokw
        clear_gpu()

        for L in lens:
            tok_s_runs, ms_runs, peak_runs = [], [], []
            for _ in range(n_repeats):
                clear_gpu()
                m = bfn().to(DEVICE).eval()
                state = m.init_state(1, DEVICE, torch.float32)
                tok = torch.randint(0, vocab_sz, (1,), device=DEVICE)

                with torch.no_grad():
                    if name == "Transformer_KV_step_FP32":
                        prefill_ids = torch.randint(0, vocab_sz, (1, L), device=DEVICE)
                        h = m.embed(prefill_ids) + m.pos_embed[:, :L, :]
                        new_st = []
                        for layer in m.layers:
                            h, st_l = layer.forward_with_state(h)
                            new_st.append(st_l)
                        state = new_st
                        del prefill_ids, h
                        assert state[0]["k"].shape[2] == L
                        # 2 warmup decode steps so prefill workspace is freed before peak reset
                        for w_i in range(2):
                            _, state = m.step(tok, L + w_i, state)
                    else:
                        for pos in range(32):
                            if "GLA" in name:
                                _, state = m.step(tok, pos, state)
                            else:
                                _, state = m.step(tok.unsqueeze(1), state)

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()

                    t0 = time.perf_counter()
                    for step_i in range(n_measure):
                        pos = L + 2 + step_i
                        if name == "Spectral_step_FP32":
                            _, state = m.step(tok.unsqueeze(1), state)
                        else:
                            _, state = m.step(tok, pos, state)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    dt = time.perf_counter() - t0

                if name == "Transformer_KV_step_FP32":
                    assert state[0]["k"].shape[2] == L + 2 + n_measure

                tok_s_runs.append(n_measure / dt)
                ms_runs.append((dt / n_measure) * 1000.0)
                peak_runs.append(torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0)
                del m, state, tok
                clear_gpu()

            rec = {
                "decode_tok_s": round(float(np.mean(tok_s_runs)), 1),
                "decode_tok_s_std": round(float(np.std(tok_s_runs, ddof=1)), 1),
                "ms_per_tok": round(float(np.mean(ms_runs)), 3),
                "peak_alloc_mb": round(float(np.mean(peak_runs)), 1),
                "n_repeats": n_repeats,
            }
            results[name][str(L)] = rec
            print(
                f"  {name:<26} L={L:<4} | {rec['decode_tok_s']:>6.1f} +- {rec['decode_tok_s_std']:<4.1f} tok/s "
                f"({rec['ms_per_tok']:>5.2f} ms/tok) | Steady Peak={rec['peak_alloc_mb']:>5.1f} MB",
                flush=True,
            )

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LOGS_DIR / "step_decode_verified.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"  Saved verified step() decode results to {out_path}")
    return results


def time_one_epoch_wikitext() -> dict:
    print("\n=== [3/4] 1-EPOCH WIKITEXT-2 CALIBRATION TIMER (B=32, L=128, FP32) ===")
    vocab_sz, build_split = get_wikitext2(batch_sz=32)
    train_loader = build_split("train", shuffle=True, seed=42)
    timings = {}

    specs = [
        ("TransformerLM (d=0.1)", lambda: TransformerLM(vocab_sz=vocab_sz, d_model=256, n_layers=6, n_heads=4, block_sz=128, dropout=0.1)),
        ("ChongGrassmannLM (d=0.1)", lambda: ChongGrassmannLM(vocab_sz=vocab_sz, d_model=256, n_layers=6, r=32, block_sz=128, dropout=0.1)),
        ("SpectralGrassmannLM (d=0.2)", lambda: SpectralGrassmannLM(vocab_sz=vocab_sz, d_model=256, n_layers=6, r=8, k=3, window_offsets=(1, 2, 4, 8, 12, 16), num_slots=8, dropout=0.2, use_final_ln=False)),
    ]

    for name, bfn in specs:
        clear_gpu()
        set_seed(42)
        m = bfn().to(DEVICE).train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for (batch,) in train_loader:
            batch = batch.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m(batch[:, :-1]).reshape(-1, vocab_sz), batch[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        mins_12ep = (secs * 12.0) / 60.0
        timings[name] = {"sec_per_ep": round(secs, 1), "est_12ep_mins": round(mins_12ep, 1)}
        print(f"  {name:<30} | {secs:>5.1f} s/epoch -> {mins_12ep:>5.1f} min per 12-ep run", flush=True)
        del m, opt
        clear_gpu()

    t_tr = timings["TransformerLM (d=0.1)"]["est_12ep_mins"]
    t_ch = timings["ChongGrassmannLM (d=0.1)"]["est_12ep_mins"]
    t_sp = timings["SpectralGrassmannLM (d=0.2)"]["est_12ep_mins"]
    c2_local_hrs = (5 * t_tr + 5 * t_ch + 1 * t_sp) / 60.0
    c1_local_hrs = (12 * t_sp) / 60.0
    print(f"\n  [PROJECTED LOCAL TIME] C2 (Dropout+LR2e-3, 11 runs): {c2_local_hrs:.2f} hrs | C1 (Tuned Ablation, 12 runs): {c1_local_hrs:.2f} hrs")
    return timings


def smoke_mqar_gla_chrono() -> dict:
    print("\n=== [4/4] 10-EPOCH MQAR L=64 CAPABILITY SMOKE (TESTING GLA CHRONO-INIT FIX) ===")
    L = 64
    num_keys, num_vals = 16, 16
    vocab_sz = 1 + num_keys + num_vals
    tr_x, _ = generate_associative_recall_dataset(2000, L, 3, num_keys, num_vals, min_lag=32, seed=42)
    va_x, _ = generate_associative_recall_dataset(400, L, 3, num_keys, num_vals, min_lag=32, seed=1337)
    tr_x, va_x = tr_x.to(DEVICE), va_x.to(DEVICE)

    models = [
        ("TransformerLM", lambda: TransformerLM(vocab_sz=vocab_sz, d_model=128, n_layers=2, n_heads=4, block_sz=L, d_ff=256)),
        ("GLA_Default (a0=0.495)", lambda: GatedLinearAttentionLM(vocab_sz=vocab_sz, d_model=128, n_layers=2, n_heads=4, block_sz=L, d_ff=256, dropout=0.0, chrono_init=False)),
        ("GLA_Chrono  (a0=0.95) ", lambda: GatedLinearAttentionLM(vocab_sz=vocab_sz, d_model=128, n_layers=2, n_heads=4, block_sz=L, d_ff=256, dropout=0.0, chrono_init=True)),
        ("Spectral_r16_Chrono   ", lambda: SpectralGrassmannLM(vocab_sz=vocab_sz, d_model=128, n_layers=2, r=16, k=3, window_offsets=(1, 2, 4, 8, 12, 16), num_slots=8, d_ff=256)),
    ]

    out = {}
    epochs = 10
    for name, bfn in models:
        clear_gpu()
        set_seed(42)
        m = bfn().to(DEVICE)
        if "Spectral" in name:
            for ly in m.layers:
                torch.nn.init.constant_(ly.W_alpha.bias, 3.0)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        t0 = time.perf_counter()
        best_acc = 0.0
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(tr_x.size(0), device=DEVICE)
            for i in range(0, tr_x.size(0), 128):
                bx = tr_x[perm[i:i+128]]
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m(bx[:, :-1])[:, -1, :], bx[:, -1])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                acc = (m(va_x[:, :-1])[:, -1, :].argmax(-1) == va_x[:, -1]).float().mean().item() * 100.0
                best_acc = max(best_acc, acc)
        dt = time.perf_counter() - t0
        out[name.strip()] = {"best_acc_10ep": round(best_acc, 2), "secs_10ep": round(dt, 1), "est_50ep_secs": round(dt * 5.0, 1)}
        print(f"  {name} | 10-ep Val Acc = {best_acc:>6.2f}% | {dt:>5.1f}s (est 50-ep: {dt*5.0:>5.1f}s)", flush=True)
        del m, opt
        clear_gpu()
    return out


if __name__ == "__main__":
    t_start = time.perf_counter()
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    check_preflight_assertions()
    benchmark_real_step_decode()
    time_one_epoch_wikitext()
    smoke_mqar_gla_chrono()
    print(f"\nTotal smoke/timing wall time: {time.perf_counter() - t_start:.1f}s")
