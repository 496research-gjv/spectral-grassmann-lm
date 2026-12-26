"""
Unit tests for Tikhonov spectral projector, push-through equivalence, parallel associative scan,
and model architectural invariants (causality, parameter counts, and checkpoint compatibility).
"""
from pathlib import Path
import pytest
import torch
from spectral_grassmann.projectors import (
    tikhonov_push_through,
    tikhonov_ambient_projector,
    associative_affine_scan,
)
from spectral_grassmann.model import (
    SpectralGrassmannLM,
    ChongGrassmannLM,
    TransformerLM,
)


def test_push_through_identity_equivalence():
    B, L, r, k = 2, 4, 8, 3
    Z = torch.randn(B, L, r, k)
    gamma = torch.tensor(0.1)

    P_fast = tikhonov_push_through(Z, gamma)

    # Ambient evaluation: S = Z Z^T
    S = torch.einsum("blri,blsi->blrs", Z, Z)
    P_ambient = tikhonov_ambient_projector(S, gamma)

    diff = torch.max(torch.abs(P_fast - P_ambient)).item()
    assert diff < 1e-5, f"Push-through identity differs from ambient: {diff}"


def test_spectral_projector_bounds():
    B, L, r, k = 1, 2, 8, 3
    Z = torch.randn(B, L, r, k)
    gamma = torch.tensor(0.5)
    P = tikhonov_push_through(Z, gamma)

    # Eigenvalues of P must lie strictly in [0, 1)
    eigs = torch.linalg.eigvalsh(P)
    assert (eigs >= -1e-6).all(), "Negative eigenvalues in projector!"
    assert (eigs < 1.0).all(), "Eigenvalues exceed 1.0 in projector!"


def test_associative_affine_scan_equivalence():
    B, L, J, r = 2, 16, 4, 8
    alpha = torch.sigmoid(torch.randn(B, L, J)) * 0.99
    z = torch.randn(B, L, r)
    pi = torch.softmax(torch.randn(B, L, J), dim=-1)
    outer = z.unsqueeze(-1) * z.unsqueeze(-2)
    B_step = pi.unsqueeze(-1).unsqueeze(-1) * outer.unsqueeze(2)

    S_parallel = associative_affine_scan(alpha, B_step)

    S_seq = torch.zeros_like(B_step)
    state = torch.zeros(B, J, r, r)
    for t in range(L):
        state = alpha[:, t, :, None, None] * state + B_step[:, t]
        S_seq[:, t] = state

    max_err = torch.max(torch.abs(S_parallel - S_seq)).item()
    assert max_err < 1e-5, f"Parallel scan differs from sequential recurrence: {max_err}"


def test_strict_autoregressive_causality():
    vocab_sz = 200
    seq_len = 32
    t_split = seq_len // 2
    x_orig = torch.randint(0, vocab_sz, (2, seq_len))
    x_mut = x_orig.clone()
    x_mut[:, t_split:] = torch.randint(0, vocab_sz, (2, seq_len - t_split))

    models = [
        SpectralGrassmannLM(vocab_sz=vocab_sz, d_model=64, n_layers=2, d_ff=128),
        ChongGrassmannLM(vocab_sz=vocab_sz, d_model=64, n_layers=2, r=16, block_sz=seq_len, d_ff=128),
        TransformerLM(vocab_sz=vocab_sz, d_model=64, n_layers=2, n_heads=2, block_sz=seq_len, d_ff=128),
    ]
    for model in models:
        model.eval()
        with torch.no_grad():
            out_orig = model(x_orig)
            out_mut = model(x_mut)
        err = torch.max(torch.abs(out_orig[:, :t_split] - out_mut[:, :t_split])).item()
        assert err < 1e-5, f"Causality leakage in {model.__class__.__name__}: {err}"


def test_paper_parameter_counts():
    vocab_sz = 30522

    # Table 1 Models
    t_lm = TransformerLM(vocab_sz=vocab_sz, d_model=256, n_layers=6, n_heads=4)
    c_lm = ChongGrassmannLM(vocab_sz=vocab_sz, d_model=256, n_layers=6, r=32)
    s_lm_t1 = SpectralGrassmannLM(vocab_sz=vocab_sz, d_model=256, n_layers=6, use_final_ln=False)

    assert sum(p.numel() for p in t_lm.parameters()) == 12_584_960
    assert sum(p.numel() for p in c_lm.parameters()) == 12_606_656
    assert sum(p.numel() for p in s_lm_t1.parameters()) == 11_923_446

    # Table 2 (2^3 Factorial Ablation Matrix)
    expected_ablation_params = [
        (True, 8, True, 11_923_958),   # M0_Full
        (False, 8, True, 11_923_190),  # M1_NoRotors
        (True, 1, True, 11_888_450),   # M2_SingleSlot
        (True, 8, False, 11_923_910),  # M3_NoSpectral
        (False, 1, True, 11_887_682),  # M4_NoRot_1Slot
        (False, 8, False, 11_923_142), # M5_NoRot_NoSpc
        (True, 1, False, 11_888_444),  # M6_1Slot_NoSpc
        (False, 1, False, 11_887_676), # M7_Minimal
    ]
    for rotors, slots, spectral, expected in expected_ablation_params:
        m = SpectralGrassmannLM(
            vocab_sz=vocab_sz,
            d_model=256,
            n_layers=6,
            use_rotors=rotors,
            num_slots=slots,
            use_spectral_map=spectral,
            use_final_ln=True,
        )
        actual = sum(p.numel() for p in m.parameters())
        assert actual == expected, f"Mismatch for (rotors={rotors}, slots={slots}, spectral={spectral}): {actual} != {expected}"


def test_checkpoint_loading_if_present():
    ckpt_path = Path(__file__).resolve().parent.parent / "checkpoints" / "M0_Full_best.pt"
    if not ckpt_path.is_file():
        pytest.skip("M0_Full_best.pt not present")
    model = SpectralGrassmannLM(vocab_sz=30522, d_model=256, n_layers=6)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)


def test_recurrent_step_matches_parallel_forward():
    torch.manual_seed(42)
    B, L, V = 2, 40, 200
    model = SpectralGrassmannLM(vocab_sz=V, d_model=64, n_layers=2, r=8, k=3, num_slots=4, d_ff=128)
    model.eval()

    x = torch.randint(0, V, (B, L))
    with torch.no_grad():
        logits_parallel = model(x)

        states = model.init_state(B, device=x.device)
        step_logits = []
        for t in range(L):
            out_t, states = model.step(x[:, t], states)
            step_logits.append(out_t)
        logits_recurrent = torch.stack(step_logits, dim=1)

    max_diff = torch.max(torch.abs(logits_parallel - logits_recurrent)).item()
    assert max_diff < 1e-4, f"O(1) recurrent step() diverged from parallel forward(): {max_diff}"


def test_constant_memory_generate():
    torch.manual_seed(42)
    B, L_prompt, max_new, V = 2, 10, 8, 100
    model = SpectralGrassmannLM(vocab_sz=V, d_model=32, n_layers=2, r=8, k=3, num_slots=2, d_ff=64)
    model.eval()

    prompt = torch.randint(0, V, (B, L_prompt))
    out_gen = model.generate(prompt, max_new_tokens=max_new, temperature=0.0)
    assert out_gen.shape == (B, L_prompt + max_new)
    assert torch.equal(out_gen[:, :L_prompt], prompt)

    # Verify greedy generation matches full parallel forward argmax at each step
    seq = prompt.clone()
    with torch.no_grad():
        for _ in range(max_new):
            logits = model(seq)
            next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            seq = torch.cat([seq, next_tok], dim=1)
    assert torch.equal(out_gen, seq), "O(1)-memory generate() did not match full-sequence greedy decoding!"

