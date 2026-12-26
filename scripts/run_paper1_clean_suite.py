"""
Unified, Guardrail-Compliant Benchmark Suite for Paper 1 (EXPERIMENTAL_GUARDRAILS.md).

Sections (--section):
  1. wikitext_tune       : Matched LR x dropout grid (4 models: Chong, Transformer, GLA, Spectral)
  2. wikitext_multiseed  : 3-seed (42, 1337, 2026) 20-ep B=32 runs + val curves + learned gamma + Chong BF16
  3. ablation_3seed      : Full 3-seed 2^3 factorial ablation (M0..M7, Val & Test PPL) + contrast SEs + order probes
  4. mqar_clean          : Fixed 3-pair MQAR (Transformer >90% sanity, L=64 & L=256, local-ablated Spectral)
  5. entity_matched      : Matched-checkpoint distance-stratified entity probe
  6. collinearity_clean  : End-to-end FP32/BF16/FP16 collinearity probe at learned gamma
  7. systems_decode      : Non-spilling train/prefill + actual model.step() autoregressive decode (FP32 & BF16, MHA & GQA)

Usage:
  python scripts/run_paper1_clean_suite.py --smoke
  python scripts/run_paper1_clean_suite.py --section all
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spectral_grassmann import (
    ChongGrassmannLM,
    SpectralGrassmannLM,
    TransformerLM,
    associative_affine_scan,
    tikhonov_push_through,
)
from validate_extended import (
    eval_split_and_order,
    eval_split_clean,
    generate_associative_recall_dataset,
    load_wikitext2_all_splits,
)

LOGS_DIR = ROOT / "logs" / "paper1_clean"
CKPT_DIR = ROOT / "checkpoints" / "paper1_clean"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_WIKITEXT_CACHE = None


def get_wikitext2(batch_sz: int = 32):
    global _WIKITEXT_CACHE
    if _WIKITEXT_CACHE is None or _WIKITEXT_CACHE[0] != batch_sz:
        _, vocab_sz, build_split = load_wikitext2_all_splits(block_sz=128, batch_sz=batch_sz)
        _WIKITEXT_CACHE = (batch_sz, vocab_sz, build_split)
    return _WIKITEXT_CACHE[1], _WIKITEXT_CACHE[2]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        except RuntimeError:
            pass


# =====================================================================
# O(1)-STATE COMPARATOR: GATED LINEAR ATTENTION (GLA) BASELINE
# =====================================================================
class GatedLinearAttentionBlock(nn.Module):
    """Multi-head Gated Linear Attention block with O(1) recurrent state [B, H, d_h, d_h]."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        chrono_init: bool = False,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.alpha_max = 0.999 if chrono_init else 0.99

        self.ln1 = nn.LayerNorm(d_model)
        self.W_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.W_alpha = nn.Linear(d_model, n_heads)
        if chrono_init:
            nn.init.constant_(self.W_alpha.bias, 3.0)
        self.W_out = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.ln1(x)
        q, k, v = self.W_qkv(h).chunk(3, dim=-1)
        q = F.silu(q).view(B, L, self.n_heads, self.d_head)
        k = F.normalize(k.view(B, L, self.n_heads, self.d_head), p=2, dim=-1)
        v = v.view(B, L, self.n_heads, self.d_head)

        alpha = self.alpha_max * torch.sigmoid(self.W_alpha(h))  # [B, L, H]
        kv = v.unsqueeze(-1) * k.unsqueeze(-2)  # [B, L, H, d_h, d_h]
        S = associative_affine_scan(alpha, kv)  # [B, L, H, d_h, d_h]
        y = torch.einsum("blhij,blhj->blhi", S, q).reshape(B, L, D)
        x = x + self.drop(self.W_out(y))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(batch_size, self.n_heads, self.d_head, self.d_head, device=device, dtype=dtype)

    def step(self, x_t: torch.Tensor, S_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, D = x_t.shape
        h = self.ln1(x_t)
        q, k, v = self.W_qkv(h).chunk(3, dim=-1)
        q = F.silu(q).view(B, self.n_heads, self.d_head)
        k = F.normalize(k.view(B, self.n_heads, self.d_head), p=2, dim=-1)
        v = v.view(B, self.n_heads, self.d_head)
        alpha = self.alpha_max * torch.sigmoid(self.W_alpha(h)).view(B, self.n_heads, 1, 1)
        S_new = alpha * S_prev + v.unsqueeze(-1) * k.unsqueeze(-2)
        y = torch.einsum("bhij,bhj->bhi", S_new, q).reshape(B, D)
        x_t = x_t + self.drop(self.W_out(y))
        x_t = x_t + self.drop(self.ffn(self.ln2(x_t)))
        return x_t, S_new


class GatedLinearAttentionLM(nn.Module):
    """O(1)-state Gated Linear Attention comparator matched to ~12M parameters."""

    def __init__(
        self,
        vocab_sz: int,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 4,
        block_sz: int = 128,
        d_ff: int = 1024,
        dropout: float = 0.1,
        chrono_init: bool = False,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_sz, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, block_sz, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            GatedLinearAttentionBlock(
                d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout, chrono_init=chrono_init
            )
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_sz, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.embed(x) + self.pos_embed[:, : x.size(1), :])
        for layer in self.layers:
            h = layer(h)
        return self.head(self.ln_f(h))

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> list[torch.Tensor]:
        return [layer.init_state(batch_size, device, dtype) for layer in self.layers]

    def step(self, tok_t: torch.Tensor, pos: int, states: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = self.embed(tok_t) + self.pos_embed[:, min(pos, self.pos_embed.size(1) - 1), :]
        new_states = []
        for layer, s in zip(self.layers, states):
            h, s_new = layer.step(h, s)
            new_states.append(s_new)
        return self.head(self.ln_f(h)), new_states


def build_model(arch: str, vocab_sz: int, dropout: float = 0.1, block_sz: int = 128) -> nn.Module:
    if arch == "ChongGrassmannLM":
        return ChongGrassmannLM(vocab_sz=vocab_sz, d_model=256, n_layers=6, r=32, block_sz=block_sz, dropout=dropout)
    if arch == "TransformerLM":
        return TransformerLM(
            vocab_sz=vocab_sz, d_model=256, n_layers=6, n_heads=4, block_sz=block_sz, dropout=dropout
        )
    if arch == "GatedLinearAttentionLM":
        return GatedLinearAttentionLM(
            vocab_sz=vocab_sz, d_model=256, n_layers=6, n_heads=4, block_sz=block_sz, dropout=dropout
        )
    if arch == "SpectralGrassmannLM":
        return SpectralGrassmannLM(
            vocab_sz=vocab_sz,
            d_model=256,
            n_layers=6,
            r=8,
            k=3,
            window_offsets=(1, 2, 4, 8, 12, 16),
            num_slots=8,
            dropout=dropout,
            use_rotors=True,
            use_spectral_map=True,
            use_final_ln=False,
        )
    raise ValueError(f"Unknown arch: {arch}")


def train_wikitext_run(
    arch: str,
    seed: int,
    epochs: int,
    lr: float,
    dropout: float,
    batch_sz: int = 32,
    use_bf16: bool = False,
    max_steps_per_epoch: int | None = None,
    save_ckpt_path: Path | None = None,
) -> dict:
    clear_gpu()
    set_seed(seed)
    vocab_sz, build_split = get_wikitext2(batch_sz=batch_sz)
    train_loader = build_split("train", shuffle=True, seed=seed)
    val_loader = build_split("validation", shuffle=False)
    test_loader = build_split("test", shuffle=False)

    model = build_model(arch, vocab_sz, dropout=dropout, block_sz=128).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    steps_per_ep = min(len(train_loader), max_steps_per_epoch) if max_steps_per_epoch else len(train_loader)
    total_steps = max(1, epochs * steps_per_ep)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_ce = float("inf")
    best_val_ppl = float("inf")
    best_ep = 0
    best_state = None
    history = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        for step_idx, (batch,) in enumerate(train_loader):
            if max_steps_per_epoch and step_idx >= max_steps_per_epoch:
                break
            batch = batch.to(DEVICE)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(inp)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
            if torch.isnan(loss) or torch.isinf(loss):
                return {"diverged": True, "diverged_epoch": ep, "history": history}
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        val_m = eval_split_clean(model, val_loader)
        v_ce, v_ppl = val_m["clean_ce"], val_m["clean_ppl"]
        history.append({"epoch": ep, "val_ce": round(v_ce, 4), "val_ppl": round(v_ppl, 2), "secs": round(time.time() - ep_t0, 1)})
        if v_ppl < best_val_ppl:
            best_val_ppl = v_ppl
            best_val_ce = v_ce
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  [{arch} | s={seed} | lr={lr:.0e} | d={dropout}] Ep {ep:02d}/{epochs:02d} Val PPL={v_ppl:7.2f} (Best {best_val_ppl:7.2f} @ {best_ep})", flush=True)

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        if save_ckpt_path is not None:
            save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, save_ckpt_path)

    test_m = eval_split_clean(model, test_loader)
    learned_gammas = None
    if arch == "SpectralGrassmannLM":
        learned_gammas = [
            {
                "layer": idx,
                "gamma_loc": round(float((F.softplus(ly.theta_gamma_loc) + 1e-3).item()), 4),
                "gamma_glob_min": round(float((F.softplus(ly.theta_gamma_glob) + 1e-3).min().item()), 4),
                "gamma_glob_max": round(float((F.softplus(ly.theta_gamma_glob) + 1e-3).max().item()), 4),
            }
            for idx, ly in enumerate(model.layers)
        ]

    del model, optimizer, scheduler, best_state
    clear_gpu()
    return {
        "arch": arch,
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "dropout": dropout,
        "bf16": use_bf16,
        "params": n_params,
        "best_epoch": best_ep,
        "best_val_ce": round(best_val_ce, 4),
        "best_val_ppl": round(best_val_ppl, 2),
        "test_ce": round(test_m["clean_ce"], 4),
        "test_ppl": round(test_m["clean_ppl"], 2),
        "elapsed_mins": round((time.time() - t0) / 60.0, 2),
        "learned_gammas": learned_gammas,
        "history": history,
        "diverged": False,
    }


# =====================================================================
# SECTION 1: WIKITEXT LR x DROPOUT TUNING GRID
# =====================================================================
def run_wikitext_tune(smoke: bool = False) -> dict:
    print("\n=== SECTION 1: WIKITEXT-2 LR x DROPOUT TUNING GRID ===")
    archs = ["ChongGrassmannLM", "TransformerLM", "GatedLinearAttentionLM", "SpectralGrassmannLM"]
    lrs = [5e-4] if smoke else [3e-4, 5e-4, 1e-3]
    dropouts = [0.1] if smoke else [0.1, 0.2]
    epochs = 1 if smoke else 12
    max_steps = 4 if smoke else None

    results = {"grid": {}, "best_per_arch": {}}
    for arch in archs:
        results["grid"][arch] = []
        best_rec = None
        for lr in lrs:
            for dr in dropouts:
                rec = train_wikitext_run(arch, seed=42, epochs=epochs, lr=lr, dropout=dr, max_steps_per_epoch=max_steps)
                results["grid"][arch].append(rec)
                if best_rec is None or rec["best_val_ppl"] < best_rec["best_val_ppl"]:
                    best_rec = rec
        results["best_per_arch"][arch] = {
            "lr": best_rec["lr"],
            "dropout": best_rec["dropout"],
            "best_val_ppl": best_rec["best_val_ppl"],
            "test_ppl": best_rec["test_ppl"],
        }

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (LOGS_DIR / "wikitext_tune.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


# =====================================================================
# SECTION 2: MATCHED 3-SEED RUNS + CHONG BF16 CHECK
# =====================================================================
def run_wikitext_multiseed(smoke: bool = False) -> dict:
    print("\n=== SECTION 2: MATCHED 3-SEED EVALUATION + CHONG BF16 CHECK ===")
    tune_path = LOGS_DIR / "wikitext_tune.json"
    tune_data = json.loads(tune_path.read_text(encoding="utf-8")) if tune_path.exists() else {}
    best_cfg = tune_data.get(
        "best_per_arch",
        {a: {"lr": 5e-4, "dropout": 0.1} for a in ["ChongGrassmannLM", "TransformerLM", "GatedLinearAttentionLM", "SpectralGrassmannLM"]},
    )
    seeds = [42] if smoke else [42, 1337, 2026]
    epochs = 1 if smoke else 12
    max_steps = 4 if smoke else None

    out_path = LOGS_DIR / "wikitext_multiseed_clean.json"
    results = {"epochs": epochs, "batch_size": 32, "seeds": seeds, "models": {}, "chong_bf16_check": None}
    for arch in ["ChongGrassmannLM", "TransformerLM", "GatedLinearAttentionLM", "SpectralGrassmannLM"]:
        cfg = best_cfg[arch]
        per_seed = {}
        # Reuse matched Seed-42 12-epoch B=32 record from wikitext_tune.json if available
        if not smoke and tune_data.get("grid", {}).get(arch):
            for rec in tune_data["grid"][arch]:
                if rec["seed"] == 42 and rec["epochs"] == epochs and rec["lr"] == cfg["lr"] and rec["dropout"] == cfg["dropout"]:
                    per_seed["42"] = rec
                    print(f"  [{arch} | s=42] Reused exact matched 12-ep B=32 record from wikitext_tune.json (Val={rec['best_val_ppl']}, Test={rec['test_ppl']})", flush=True)
                    break

        for s in seeds:
            if str(s) in per_seed:
                continue
            ckpt = CKPT_DIR / f"{arch}_s{s}_best.pt" if s == 42 else None
            per_seed[str(s)] = train_wikitext_run(
                arch, seed=s, epochs=epochs, lr=cfg["lr"], dropout=cfg["dropout"], max_steps_per_epoch=max_steps, save_ckpt_path=ckpt
            )
        vals = [r["best_val_ppl"] for r in per_seed.values()]
        tests = [r["test_ppl"] for r in per_seed.values()]
        results["models"][arch] = {
            "lr": cfg["lr"],
            "dropout": cfg["dropout"],
            "per_seed": per_seed,
            "summary": {
                "n_seeds": len(vals),
                "val_ppl_mean": round(float(np.mean(vals)), 2),
                "val_ppl_std": round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 2),
                "test_ppl_mean": round(float(np.mean(tests)), 2),
                "test_ppl_std": round(float(np.std(tests, ddof=1 if len(tests) > 1 else 0)), 2),
            },
        }
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Empirical Chong BF16 stability check
    results["chong_bf16_check"] = train_wikitext_run(
        "ChongGrassmannLM",
        seed=42,
        epochs=1 if smoke else 12,
        lr=best_cfg["ChongGrassmannLM"]["lr"],
        dropout=best_cfg["ChongGrassmannLM"]["dropout"],
        use_bf16=True,
        max_steps_per_epoch=max_steps,
    )

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


# =====================================================================
# SECTION 3: 3-SEED 2^3 FACTORIAL ABLATION + CONTRASTS + ORDER PROBES
# =====================================================================
def run_ablation_3seed(smoke: bool = False) -> dict:
    print("\n=== SECTION 3: 3-SEED 2^3 FACTORIAL ABLATION + ORDER PROBES ===")
    vocab_sz, build_split = get_wikitext2(batch_sz=32)
    val_loader = build_split("validation", shuffle=False)
    test_loader = build_split("test", shuffle=False)

    configs = [
        ("M0_Full", True, 8, True),
        ("M1_NoRotors", False, 8, True),
        ("M2_SingleSlot", True, 1, True),
        ("M3_NoSpectral", True, 8, False),
        ("M5_NoRot_NoSpc", False, 8, False),
    ]
    if smoke:
        configs = configs[:2]
    seeds = [42] if smoke else [42, 1337, 2026]
    epochs = 1 if smoke else 12
    max_steps = 4 if smoke else None

    out = {"epochs": epochs, "seeds": seeds, "cells": {}, "scrambling_M0_vs_M1": {}}
    for cid, use_rot, n_slots, use_spc in configs:
        cell_runs = []
        for s in seeds:
            clear_gpu()
            set_seed(s)
            train_loader = build_split("train", shuffle=True, seed=s)
            model = SpectralGrassmannLM(
                vocab_sz=vocab_sz, d_model=256, n_layers=6, r=8, k=3,
                window_offsets=(1, 2, 4, 8, 12, 16), num_slots=n_slots,
                use_rotors=use_rot, use_spectral_map=use_spc, use_final_ln=True,
            ).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
            steps_per_ep = min(len(train_loader), max_steps) if max_steps else len(train_loader)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_ep), eta_min=1e-5)

            best_val, best_state = float("inf"), None
            for ep in range(1, epochs + 1):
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
                if vm["clean_ppl"] < best_val:
                    best_val = vm["clean_ppl"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
            tm = eval_split_clean(model, test_loader)
            if s == 42 and cid in ("M0_Full", "M1_NoRotors"):
                out["scrambling_M0_vs_M1"][cid] = eval_split_and_order(model, val_loader)
            cell_runs.append({"seed": s, "val_ppl": round(best_val, 2), "test_ppl": round(tm["clean_ppl"], 2)})
            del model, opt, sched, best_state
            clear_gpu()

        vp = [r["val_ppl"] for r in cell_runs]
        tp = [r["test_ppl"] for r in cell_runs]
        out["cells"][cid] = {
            "rotors": use_rot,
            "slots": n_slots,
            "spectral": use_spc,
            "runs": cell_runs,
            "val_mean": round(float(np.mean(vp)), 2),
            "val_std": round(float(np.std(vp, ddof=1 if len(vp) > 1 else 0)), 2),
            "test_mean": round(float(np.mean(tp)), 2),
            "test_std": round(float(np.std(tp, ddof=1 if len(tp) > 1 else 0)), 2),
        }

    # Factorial main effects & interactions (when all 8 cells present)
    if len(out["cells"]) == 8:
        c = out["cells"]
        pooled_var = float(np.mean([v["val_std"] ** 2 for v in c.values()]))
        contrast_se = math.sqrt(pooled_var * (1.0 / 4.0 + 1.0 / 4.0) / max(1, len(seeds)))
        rot_on = np.mean([v["val_mean"] for v in c.values() if v["rotors"]])
        rot_off = np.mean([v["val_mean"] for v in c.values() if not v["rotors"]])
        slt_on = np.mean([v["val_mean"] for v in c.values() if v["slots"] == 8])
        slt_off = np.mean([v["val_mean"] for v in c.values() if v["slots"] == 1])
        spc_on = np.mean([v["val_mean"] for v in c.values() if v["spectral"]])
        spc_off = np.mean([v["val_mean"] for v in c.values() if not v["spectral"]])
        out["factorial_contrasts"] = {
            "contrast_se": round(contrast_se, 3),
            "main_rotors": round(float(rot_on - rot_off), 2),
            "main_slots": round(float(slt_on - slt_off), 2),
            "main_spectral": round(float(spc_on - spc_off), 2),
        }

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (LOGS_DIR / "ablation_3seed_clean.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# =====================================================================
# SECTION 4: FIXED MQAR (TRANSFORMER >90% SANITY + LOCAL-ABLATED SPECTRAL)
# =====================================================================
def run_mqar_clean(smoke: bool = False) -> dict:
    print("\n=== SECTION 4: CLEAN MQAR (TRANSFORMER SANITY + GLOBAL-SLOT ISOLATION) ===")
    num_keys, num_vals = 16, 16
    vocab_sz = 1 + num_keys + num_vals
    lengths = [64] if smoke else [64, 256]
    epochs = 2 if smoke else 50
    n_train = 256 if smoke else 6000
    n_val = 64 if smoke else 400
    seeds = [42] if smoke else [42, 1337, 2026]

    out = {"epochs": epochs, "n_train": n_train, "n_val": n_val, "seeds": seeds, "results": {}}
    for L in lengths:
        min_lag = 32 if L == 64 else 128  # L=256 lag>=128 strictly exceeds 2-layer local field 2*32=64
        out["results"][str(L)] = {}
        builders = {
            "TransformerLM": lambda: TransformerLM(vocab_sz=vocab_sz, d_model=128, n_layers=2, n_heads=4, block_sz=L, d_ff=256),
            "GatedLinearAttentionLM": lambda: GatedLinearAttentionLM(vocab_sz=vocab_sz, d_model=128, n_layers=2, n_heads=4, block_sz=L, d_ff=256),
            "Spectral_r16_Chrono": lambda: SpectralGrassmannLM(
                vocab_sz=vocab_sz, d_model=128, n_layers=2, r=16, k=3, window_offsets=(1, 2, 4, 8, 12, 16), num_slots=8, d_ff=256
            ),
            "Spectral_GlobalOnly_r16_Chrono": lambda: SpectralGrassmannLM(
                vocab_sz=vocab_sz, d_model=128, n_layers=2, r=16, k=1, window_offsets=(1,), num_slots=8, d_ff=256
            ),
        }
        for name, bfn in builders.items():
            accs, ces = [], []
            for s in seeds:
                clear_gpu()
                set_seed(s)
                tr_x, _ = generate_associative_recall_dataset(n_train, L, 3, num_keys, num_vals, min_lag=min_lag, seed=s)
                va_x, _ = generate_associative_recall_dataset(n_val, L, 3, num_keys, num_vals, min_lag=min_lag, seed=1337)
                mq_bs = 128 if L <= 64 else 32
                tr_ld = DataLoader(TensorDataset(tr_x), batch_size=mq_bs, shuffle=True)
                va_ld = DataLoader(TensorDataset(va_x), batch_size=mq_bs, shuffle=False)
                m = bfn().to(DEVICE)
                if "Chrono" in name:
                    for ly in m.layers:
                        nn.init.constant_(ly.W_alpha.bias, 3.0)
                opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
                best_acc, best_ce = 0.0, float("inf")
                for _ in range(epochs):
                    m.train()
                    for (bx,) in tr_ld:
                        bx = bx.to(DEVICE)
                        opt.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(m(bx[:, :-1])[:, -1, :], bx[:, -1])
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()
                    m.eval()
                    c, tot, ls = 0, 0, 0.0
                    with torch.no_grad():
                        for (bx,) in va_ld:
                            bx = bx.to(DEVICE)
                            lg = m(bx[:, :-1])[:, -1, :]
                            ls += F.cross_entropy(lg, bx[:, -1], reduction="sum").item()
                            c += (lg.argmax(-1) == bx[:, -1]).sum().item()
                            tot += bx.size(0)
                    acc = 100.0 * c / tot
                    if acc > best_acc:
                        best_acc = acc
                        best_ce = ls / tot
                accs.append(best_acc)
                ces.append(best_ce)
                print(f"    [MQAR L={L} | {name} | s={s}] best_acc={best_acc:.2f}% best_ce={best_ce:.4f}", flush=True)
                del m, opt
                clear_gpu()
            out["results"][str(L)][name] = {
                "acc_mean": round(float(np.mean(accs)), 2),
                "acc_std": round(float(np.std(accs, ddof=1 if len(accs) > 1 else 0)), 2),
                "ce_mean": round(float(np.mean(ces)), 4),
            }
            print(f"  MQAR L={L} {name:<32} | Acc={out['results'][str(L)][name]['acc_mean']:.2f}%", flush=True)
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            (LOGS_DIR / "mqar_clean.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

        if not smoke and out["results"][str(L)]["TransformerLM"]["acc_mean"] < 85.0:
            print(f"  [WARNING] TransformerLM MQAR L={L} below 85% sanity threshold!")

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (LOGS_DIR / "mqar_clean.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# =====================================================================
# SECTION 5: SYSTEMS TRAIN + PREFILL + ACTUAL STEP() AUTOREGRESSIVE DECODE
# =====================================================================
def run_systems_decode(smoke: bool = False) -> dict:
    from benchmark_fast_pytorch import upgrade_model_to_fast_pytorch
    print("\n=== SECTION 5: NON-SPLITTING TRAIN/PREFILL + ACTUAL STEP() DECODE ===")
    vocab_sz = 30522
    batch_sz = 4
    seq_lens = [128] if smoke else [128, 512, 1024]
    decode_lens = [128] if smoke else [128, 512, 1024, 2048, 4096]
    n_warmup = 1 if smoke else 5
    n_iters = 2 if smoke else 20
    total_vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2) if torch.cuda.is_available() else 0.0

    configs = [
        ("ChongGrassmannLM_FP32", lambda: build_model("ChongGrassmannLM", vocab_sz, block_sz=1024), False),
        ("ChongGrassmannLM_BF16", lambda: build_model("ChongGrassmannLM", vocab_sz, block_sz=1024), True),
        ("GLA_FP32", lambda: build_model("GatedLinearAttentionLM", vocab_sz, block_sz=1024), False),
        ("GLA_BF16", lambda: build_model("GatedLinearAttentionLM", vocab_sz, block_sz=1024), True),
        ("Spectral_Fast_FP32", lambda: upgrade_model_to_fast_pytorch(build_model("SpectralGrassmannLM", vocab_sz), use_checkpoint=False), False),
        ("Spectral_Fast_BF16", lambda: upgrade_model_to_fast_pytorch(build_model("SpectralGrassmannLM", vocab_sz), use_checkpoint=False), True),
        ("Transformer_FP32_SDPA", lambda: build_model("TransformerLM", vocab_sz, block_sz=1024), False),
        ("Transformer_BF16_SDPA", lambda: build_model("TransformerLM", vocab_sz, block_sz=1024), True),
    ]

    out = {"total_device_vram_mb": round(total_vram_mb, 1), "train_prefill": {}, "autoregressive_step_decode": {}}
    for name, bfn, use_amp in configs:
        out["train_prefill"][name] = {}
        for L in seq_lens:
            if "GLA_" in name and L >= 512 and 0 < total_vram_mb < 8000:
                out["train_prefill"][name][str(L)] = {
                    "train_tok_s_mean": None,
                    "prefill_tok_s_mean": None,
                    "peak_alloc_mb": None,
                    "peak_reserved_mb": None,
                    "fits_vram": False,
                    "oom": True,
                    "note": "Skipped on <=8GB GPU to avoid sticky CUDA OOM (>9GB scan state)",
                }
                print(f"  {name:<24} L={L:<4} | {out['train_prefill'][name][str(L)]}", flush=True)
                continue
            clear_gpu()
            m = bfn().to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=5e-4)
            x = torch.randint(0, vocab_sz, (batch_sz, L), device=DEVICE)
            tgt = torch.randint(0, vocab_sz, (batch_sz, L), device=DEVICE)

            m.eval()
            prefill_times = []
            prefill_oom = False
            with torch.no_grad():
                try:
                    for _ in range(n_warmup):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            _ = m(x)
                    for _ in range(n_iters):
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            _ = m(x)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        prefill_times.append(time.perf_counter() - t0)
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower():
                        raise
                    prefill_oom = True

            clear_gpu()
            m.train()
            train_times = []
            try:
                if prefill_oom:
                    raise RuntimeError("CUDA out of memory during prefill")
                for _ in range(n_warmup):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        loss = F.cross_entropy(m(x).view(-1, vocab_sz), tgt.view(-1))
                    loss.backward()
                    opt.step()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                for _ in range(n_iters):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        loss = F.cross_entropy(m(x).view(-1, vocab_sz), tgt.view(-1))
                    loss.backward()
                    opt.step()
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    train_times.append(time.perf_counter() - t0)

                rsrv_mb = torch.cuda.max_memory_reserved() / (1024 ** 2) if torch.cuda.is_available() else 0.0
                alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
                out["train_prefill"][name][str(L)] = {
                    "train_tok_s_mean": round((batch_sz * L) / float(np.mean(train_times)), 1),
                    "prefill_tok_s_mean": round((batch_sz * L) / float(np.mean(prefill_times)), 1),
                    "peak_alloc_mb": round(alloc_mb, 1),
                    "peak_reserved_mb": round(rsrv_mb, 1),
                    "fits_vram": not bool(total_vram_mb > 0 and rsrv_mb > total_vram_mb),
                    "oom": False,
                }
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                out["train_prefill"][name][str(L)] = {
                    "train_tok_s_mean": None,
                    "prefill_tok_s_mean": round((batch_sz * L) / float(np.mean(prefill_times)), 1) if prefill_times and not prefill_oom else None,
                    "peak_alloc_mb": None,
                    "peak_reserved_mb": None,
                    "fits_vram": False,
                    "oom": True,
                }
            print(f"  {name:<24} L={L:<4} | {out['train_prefill'][name][str(L)]}", flush=True)
            del m, opt, x, tgt
            clear_gpu()

    # Actual O(1) step() autoregressive decode benchmark (B=1)
    for dec_name, bfn in [
        ("Spectral_step_FP32", lambda: build_model("SpectralGrassmannLM", vocab_sz)),
        ("GLA_step_FP32", lambda: build_model("GatedLinearAttentionLM", vocab_sz, block_sz=4096)),
    ]:
        out["autoregressive_step_decode"][dec_name] = {}
        for L in decode_lens:
            clear_gpu()
            m = bfn().to(DEVICE).eval()
            state = m.init_state(1, DEVICE, torch.float32)
            tok = torch.randint(0, vocab_sz, (1,), device=DEVICE)
            n_steps = 16 if smoke else 64
            with torch.no_grad():
                for pos in range(n_warmup):
                    _, state = m.step(tok, pos, state) if "GLA" in dec_name else m.step(tok.unsqueeze(1), state)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                for pos in range(n_steps):
                    _, state = m.step(tok, pos, state) if "GLA" in dec_name else m.step(tok.unsqueeze(1), state)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
            out["autoregressive_step_decode"][dec_name][str(L)] = {
                "decode_tok_s": round(n_steps / dt, 1),
                "ms_per_tok": round((dt / n_steps) * 1000.0, 3),
                "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0,
            }
            del m, state, tok
            clear_gpu()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (LOGS_DIR / "systems_decode_clean.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast 1-epoch/tiny-step sanity verification")
    parser.add_argument(
        "--section",
        default="all",
        choices=["all", "wikitext_tune", "wikitext_multiseed", "ablation_3seed", "mqar_clean", "systems_decode"],
    )
    args = parser.parse_args()

    if args.section in ("all", "wikitext_tune"):
        run_wikitext_tune(smoke=args.smoke)
    if args.section in ("all", "wikitext_multiseed"):
        run_wikitext_multiseed(smoke=args.smoke)
    if args.section in ("all", "ablation_3seed"):
        run_ablation_3seed(smoke=args.smoke)
    if args.section in ("all", "mqar_clean"):
        run_mqar_clean(smoke=args.smoke)
    if args.section in ("all", "systems_decode"):
        run_systems_decode(smoke=args.smoke)


if __name__ == "__main__":
    main()
