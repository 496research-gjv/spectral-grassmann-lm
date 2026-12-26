"""
Unit tests for Lie Group SO(r) Cayley rotor orthogonality and isometric half-vectorization.
"""
import pytest
import torch
from spectral_grassmann.rotors import SkewSymmetricGenerator, build_cumulative_rotors, vech_iso


def test_cayley_rotor_orthogonality():
    r = 8
    gen = SkewSymmetricGenerator(r)
    with torch.no_grad():
        gen.skew_params.normal_(0, 1)
        R = gen()
        I = torch.eye(r, dtype=R.dtype, device=R.device)
        ortho_err = torch.norm(R @ R.T - I, p="fro").item()
        assert ortho_err < 1e-5, f"Rotor failed orthogonality: Frobenius error = {ortho_err}"
        det = torch.linalg.det(R).item()
        assert abs(det - 1.0) < 1e-4, f"Rotor determinant != 1: {det}"


def test_cumulative_rotors_orthogonality():
    r, k = 8, 3
    skew_params = torch.randn(k - 1, r, r)
    Q = build_cumulative_rotors(skew_params, r, k, skew_params.device, skew_params.dtype, use_rotors=True)
    assert Q.shape == (k, r, r)
    I = torch.eye(r)
    for ell in range(k):
        ortho_err = torch.norm(Q[ell] @ Q[ell].T - I, p="fro").item()
        assert ortho_err < 1e-5, f"Cumulative rotor {ell} failed orthogonality: {ortho_err}"


def test_vech_iso_isometry():
    r = 8
    A = torch.randn(r, r)
    S1 = A + A.T
    B = torch.randn(r, r)
    S2 = B + B.T

    fro_inner = (S1 * S2).sum().item()
    v1 = vech_iso(S1)
    v2 = vech_iso(S2)
    iso_inner = (v1 * v2).sum().item()

    assert abs(fro_inner - iso_inner) < 1e-4, f"vech_iso failed isometry: {fro_inner} vs {iso_inner}"
