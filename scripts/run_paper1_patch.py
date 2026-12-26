"""
Staged, Checkpointed Patch Suite for Paper 1 (C2 Dropout/LR Bracket + C1 Tuned Ablation).

Features:
  - Pre-flight assertion verifying dropout is active on TransformerLM and ChongGrassmannLM.
  - --calibrate: 1-epoch timer (~90s on RTX 4090) printing exact projected hours & cost
    before committing to the full run.
  - Per-epoch live timing & ETA (never silent) + atomic per-run JSON checkpointing & resume.
  - Stage 1 (C2): Sweeps LR in {1e-3, 2e-3} x dropout in {0.1, 0.2} for TransformerLM &
    ChongGrassmannLM (seed 42), runs 3 seeds at each model's best setting, plus Spectral
    at LR=2e-3, d=0.2 to verify LR=1e-3 is bracketed.
  - Stage 2 (C1): Runs tuned ablation (LR=1e-3, d=0.2, use_final_ln=False, 5% warmup)
    reusing M0_Full directly from wikitext_multiseed_clean.json, in seed-first order
    (all 4 ablated configs on s=42 first, then s=1337, then s=2026).

Usage:
  python -u scripts/run_paper1_patch.py --calibrate --hourly-rate 0.90
  python -u scripts/run_paper1_patch.py --stage all
  python -u scripts/run_paper1_patch.py --stage c2
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from spectral_grassmann.model import ChongGrassmannLM, SpectralGrassmannLM, TransformerLM
from run_paper1_clean_suite import (
    DEVICE,
    LOGS_DIR,
    clear_gpu,
    eval_split_and_order,
    eval_split_clean,
    get_wikitext2,
    set_seed,
    train_wikitext_run,
)


def preflight_dropout_check() -> None:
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
        assert diff > 1e-3, f"PRE-FLIGHT FAIL: {name} dropout=0.2 had no effect (diff={diff})"
    print("  [PRE-FLIGHT PASS] Dropout verified active on ChongGrassmannLM & TransformerLM.", flush=True)
    clear_gpu()


def run_calibrate(hourly_rate: float = 0.90) -> dict:
    print(f"\n=== 1-EPOCH CALIBRATION PROBE ({DEVICE}: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===", flush=True)
    vocab_sz, build_split = get_wikitext2(batch_sz=32)
    train_loader = build_split("train", shuffle=True, seed=42)
    timings = {}

    specs = [
        ("TransformerLM", lambda: TransformerLM(vocab_sz=vocab_sz, d_model=256, n_layers=6, n_heads=4, block_sz=128, dropout=0.1)),
        ("ChongGrassmannLM", lambda: ChongGrassmannLM(vocab_sz=vocab_sz, d_model=256, n_layers=6, r=32, block_sz=128, dropout=0.1)),
        ("SpectralGrassmannLM", lambda: SpectralGrassmannLM(vocab_sz=vocab_sz, d_model=256, n_layers=6, r=8, k=3, window_offsets=(1, 2, 4, 8, 12, 16), num_slots=8, dropout=0.2, use_final_ln=False)),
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
        mins_12 = (secs * 12.0) / 60.0
        timings[name] = {"sec_per_ep": round(secs, 1), "min_per_12ep": round(mins_12, 2)}
        print(f"  {name:<22} | {secs:>5.1f} s/ep -> {mins_12:>5.2f} min per 12-ep run", flush=True)
        del m, opt
        clear_gpu()

    t_tr = timings["TransformerLM"]["min_per_12ep"]
    t_ch = timings["ChongGrassmannLM"]["min_per_12ep"]
    t_sp = timings["SpectralGrassmannLM"]["min_per_12ep"]

    # Stage 1 (C2): 6 Transformer + 6 Chong + 1 Spectral = 13 runs (1.06x factor for val/test eval overhead)
    c2_hrs = (6 * t_tr + 6 * t_ch + 1 * t_sp) * 1.06 / 60.0
    c1_1seed_hrs = (4 * t_sp) * 1.06 / 60.0
    c1_3seed_hrs = (12 * t_sp) * 1.06 / 60.0

    print("\n--- EXACT PROJECTED WALL TIME & COST ON THIS POD ---", flush=True)
    print(f"  Stage 1 (C2 only, 13 runs)           : {c2_hrs:.2f} hrs  (~${c2_hrs * hourly_rate:.2f} @ ${hourly_rate:.2f}/hr)", flush=True)
    print(f"  Stage 1 + 1-seed C1 (17 runs)        : {c2_hrs + c1_1seed_hrs:.2f} hrs  (~${(c2_hrs + c1_1seed_hrs) * hourly_rate:.2f})", flush=True)
    print(f"  Stage 1 + Full 3-seed C1 (25 runs)   : {c2_hrs + c1_3seed_hrs:.2f} hrs  (~${(c2_hrs + c1_3seed_hrs) * hourly_rate:.2f})", flush=True)
    return timings


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _summarize(per_seed: dict) -> dict:
    vals = [r["best_val_ppl"] for r in per_seed.values()]
    tests = [r["test_ppl"] for r in per_seed.values()]
    return {
        "n_seeds": len(vals),
        "val_ppl_mean": round(float(np.mean(vals)), 2),
        "val_ppl_std": round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else 0.0,
        "test_ppl_mean": round(float(np.mean(tests)), 2),
        "test_ppl_std": round(float(np.std(tests, ddof=1)), 2) if len(tests) > 1 else 0.0,
    }


def run_stage_c2(smoke: bool = False) -> dict:
    print("\n=== STAGE 1 (C2): WIRED DROPOUT + LR=2e-3 BRACKET + 3-SEED BASELINES ===", flush=True)
    out_path = LOGS_DIR / "patch_c2_dropout_lr.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() and not smoke else {
        "epochs": 1 if smoke else 12,
        "batch_size": 32,
        "tune_grid": {},
        "multiseed_wired": {},
        "spectral_lr_bracket": {},
    }

    epochs = 1 if smoke else 12
    max_steps = 4 if smoke else None
    lrs = [1e-3, 2e-3]
    drops = [0.1, 0.2]
    extra_seeds = [1337] if smoke else [1337, 2026]

    # 1. Tune TransformerLM & ChongGrassmannLM over LR x Dropout (seed 42), then run 3 seeds at best
    for arch in ["TransformerLM", "ChongGrassmannLM"]:
        out["tune_grid"].setdefault(arch, {})
        for lr in lrs:
            for d in drops:
                key = f"lr={lr:.0e}_d={d}"
                if key in out["tune_grid"][arch]:
                    print(f"  [RESUME] Skipping already-saved {arch} {key}", flush=True)
                    continue
                res = train_wikitext_run(arch, seed=42, epochs=epochs, lr=lr, dropout=d, max_steps_per_epoch=max_steps)
                out["tune_grid"][arch][key] = res
                _save_json(out_path, out)

        best_key, best_rec = min(out["tune_grid"][arch].items(), key=lambda kv: kv[1]["best_val_ppl"])
        best_lr, best_d = best_rec["lr"], best_rec["dropout"]
        print(f"  [C2 BEST {arch}] {best_key} -> Val={best_rec['best_val_ppl']:.2f}, Test={best_rec['test_ppl']:.2f}", flush=True)

        out["multiseed_wired"].setdefault(arch, {"lr": best_lr, "dropout": best_d, "per_seed": {}})
        out["multiseed_wired"][arch]["per_seed"]["42"] = best_rec
        for s in extra_seeds:
            sk = str(s)
            if sk in out["multiseed_wired"][arch]["per_seed"]:
                print(f"  [RESUME] Skipping already-saved {arch} seed={s}", flush=True)
                continue
            res = train_wikitext_run(arch, seed=s, epochs=epochs, lr=best_lr, dropout=best_d, max_steps_per_epoch=max_steps)
            out["multiseed_wired"][arch]["per_seed"][sk] = res
            out["multiseed_wired"][arch]["summary"] = _summarize(out["multiseed_wired"][arch]["per_seed"])
            _save_json(out_path, out)
        out["multiseed_wired"][arch]["summary"] = _summarize(out["multiseed_wired"][arch]["per_seed"])
        _save_json(out_path, out)

    # 2. Spectral LR=2e-3 bracket check (seed 42, d=0.2)
    sp_key = "lr=2e-03_d=0.2"
    if sp_key not in out["spectral_lr_bracket"]:
        res = train_wikitext_run("SpectralGrassmannLM", seed=42, epochs=epochs, lr=2e-3, dropout=0.2, max_steps_per_epoch=max_steps)
        out["spectral_lr_bracket"][sp_key] = res
        _save_json(out_path, out)

    print(f"  [STAGE 1 C2 COMPLETE] Saved to {out_path}", flush=True)
    return out


def _train_ablation_cell(
    cid: str,
    use_rot: bool,
    n_slots: int,
    use_spc: bool,
    vocab_sz: int,
    build_split,
    seed: int,
    epochs: int,
    max_steps: int | None,
) -> tuple[dict, dict | None]:
    clear_gpu()
    set_seed(seed)
    train_loader = build_split("train", shuffle=True, seed=seed)
    val_loader = build_split("validation", shuffle=False)
    test_loader = build_split("test", shuffle=False)

    model = SpectralGrassmannLM(
        vocab_sz=vocab_sz,
        d_model=256,
        n_layers=6,
        r=8,
        k=3,
        window_offsets=(1, 2, 4, 8, 12, 16),
        num_slots=n_slots,
        dropout=0.2,
        use_rotors=use_rot,
        use_spectral_map=use_spc,
        use_final_ln=False,
    ).to(DEVICE)

    lr = 1e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_ep = min(len(train_loader), max_steps) if max_steps else len(train_loader)
    total_steps = max(1, epochs * steps_per_ep)
    warmup = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best_val, best_state = float("inf"), None
    t_run = time.perf_counter()

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        for si, (batch,) in enumerate(train_loader):
            if max_steps and si >= max_steps:
                break
            batch = batch.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch[:, :-1]).reshape(-1, vocab_sz), batch[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        vm = eval_split_clean(model, val_loader)
        v_ppl = vm["clean_ppl"]
        if v_ppl < best_val:
            best_val = v_ppl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ep_s = time.perf_counter() - t_ep
        print(f"  [C1 {cid:<14} | s={seed}] Ep {ep:02d}/{epochs:02d} Val PPL={v_ppl:7.2f} (Best {best_val:7.2f}) | {ep_s:.1f}s/ep", flush=True)

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    tm = eval_split_clean(model, test_loader)
    scramble = eval_split_and_order(model, val_loader) if (seed == 42 and cid == "M1_NoRotors") else None
    rec = {
        "seed": seed,
        "val_ppl": round(best_val, 2),
        "test_ppl": round(tm["clean_ppl"], 2),
        "elapsed_mins": round((time.perf_counter() - t_run) / 60.0, 2),
    }
    del model, opt, sched, best_state
    clear_gpu()
    return rec, scramble


def run_stage_c1(seeds: list[int], smoke: bool = False) -> dict:
    print(f"\n=== STAGE 2 (C1): TUNED ABLATION AT LR=1e-3, d=0.2, use_final_ln=False (Seeds={seeds}) ===", flush=True)
    out_path = LOGS_DIR / "patch_c1_ablation_tuned.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() and not smoke else {
        "epochs": 1 if smoke else 12,
        "lr": 1e-3,
        "dropout": 0.2,
        "use_final_ln": False,
        "cells": {},
        "scrambling_M1_NoRotors_s42": None,
    }

    # Reuse M0_Full directly from wikitext_multiseed_clean.json if present
    ms_path = LOGS_DIR / "wikitext_multiseed_clean.json"
    if ms_path.exists() and "M0_Full" not in out["cells"]:
        ms = json.loads(ms_path.read_text(encoding="utf-8"))["models"]["SpectralGrassmannLM"]
        m0_runs = {s: {"seed": int(s), "val_ppl": r["best_val_ppl"], "test_ppl": r["test_ppl"]} for s, r in ms["per_seed"].items()}
        out["cells"]["M0_Full"] = {
            "rotors": True, "slots": 8, "spectral": True,
            "reused_from": "wikitext_multiseed_clean.json",
            "per_seed": m0_runs,
            "val_mean": ms["summary"]["val_ppl_mean"],
            "val_std": ms["summary"]["val_ppl_std"],
            "test_mean": ms["summary"]["test_ppl_mean"],
            "test_std": ms["summary"]["test_ppl_std"],
        }
        _save_json(out_path, out)

    vocab_sz, build_split = get_wikitext2(batch_sz=32)
    epochs = 1 if smoke else 12
    max_steps = 4 if smoke else None

    configs = [
        ("M1_NoRotors", False, 8, True),
        ("M2_SingleSlot", True, 1, True),
        ("M3_NoSpectral", True, 8, False),
        ("M5_NoRot_NoSpc", False, 8, False),
    ]

    # Seed-first order: finishes all 4 configs on seed 42 before moving to 1337, then 2026
    for s in seeds:
        sk = str(s)
        for cid, use_rot, n_slots, use_spc in configs:
            out["cells"].setdefault(cid, {"rotors": use_rot, "slots": n_slots, "spectral": use_spc, "per_seed": {}})
            if sk in out["cells"][cid]["per_seed"]:
                print(f"  [RESUME] Skipping already-saved {cid} seed={s}", flush=True)
                continue
            rec, scramble = _train_ablation_cell(cid, use_rot, n_slots, use_spc, vocab_sz, build_split, s, epochs, max_steps)
            out["cells"][cid]["per_seed"][sk] = rec
            if scramble is not None:
                out["scrambling_M1_NoRotors_s42"] = scramble
            runs = list(out["cells"][cid]["per_seed"].values())
            vals = [r["val_ppl"] for r in runs]
            tests = [r["test_ppl"] for r in runs]
            out["cells"][cid]["val_mean"] = round(float(np.mean(vals)), 2)
            out["cells"][cid]["val_std"] = round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else 0.0
            out["cells"][cid]["test_mean"] = round(float(np.mean(tests)), 2)
            out["cells"][cid]["test_std"] = round(float(np.std(tests, ddof=1)), 2) if len(tests) > 1 else 0.0
            _save_json(out_path, out)

    print(f"  [STAGE 2 C1 COMPLETE] Saved to {out_path}", flush=True)
    return out


def run_stage_c3_bracket(smoke: bool = False) -> dict:
    """Scope A: Bracket LR in {3e-3, 4e-3} on seed 42 for all 3 core models (~1.05 hrs on 4090)."""
    print("\n=== SCOPE A (C3): LR BRACKET CHECK (LR in {3e-3, 4e-3}, s=42) ===", flush=True)
    out_path = LOGS_DIR / "patch_c3_lr_bracket.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() and not smoke else {
        "epochs": 1 if smoke else 12,
        "batch_size": 32,
        "seed": 42,
        "runs": {},
    }
    epochs = 1 if smoke else 12
    max_steps = 4 if smoke else None
    specs = [
        ("TransformerLM", 0.1),
        ("ChongGrassmannLM", 0.1),
        ("SpectralGrassmannLM", 0.2),
    ]
    for arch, drop in specs:
        out["runs"].setdefault(arch, {})
        for lr in (3e-3, 4e-3):
            key = f"lr={lr:.0e}_d={drop}"
            if key in out["runs"][arch]:
                print(f"  [RESUME] Skipping already-saved {arch} {key}", flush=True)
                continue
            res = train_wikitext_run(arch, seed=42, epochs=epochs, lr=lr, dropout=drop, max_steps_per_epoch=max_steps)
            out["runs"][arch][key] = res
            _save_json(out_path, out)
    print(f"  [SCOPE A C3 COMPLETE] Saved to {out_path}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true", help="Run 1-epoch timing probe and exit")
    parser.add_argument("--hourly-rate", type=float, default=0.90, help="Pod $/hr for cost projection")
    parser.add_argument("--stage", choices=["c2", "c1_1seed", "c3_bracket", "all"], default="all")
    parser.add_argument("--smoke", action="store_true", help="Fast 4-step end-to-end verification")
    args = parser.parse_args()

    preflight_dropout_check()
    if args.calibrate:
        run_calibrate(hourly_rate=args.hourly_rate)
        return

    if args.stage == "c3_bracket":
        run_stage_c3_bracket(smoke=args.smoke)
        return

    run_stage_c2(smoke=args.smoke)
    if args.stage == "c1_1seed":
        run_stage_c1(seeds=[42], smoke=args.smoke)
    elif args.stage == "all":
        run_stage_c1(seeds=[42] if args.smoke else [42, 1337, 2026], smoke=args.smoke)


if __name__ == "__main__":
    main()
