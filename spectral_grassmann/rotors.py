"""
Cayley rotor transport generators on Lie algebra so(r) -> Lie group SO(r).
"""
import math
import torch
import torch.nn as nn


def vech_iso(mat: torch.Tensor) -> torch.Tensor:
    """
    Isometric half-vectorization of a symmetric matrix.
    Scales off-diagonal elements by sqrt(2) to preserve the Frobenius inner product.
    """
    r = mat.shape[-1]
    idx = torch.triu_indices(r, r, device=mat.device)
    vals = mat[..., idx[0], idx[1]]
    scale = torch.ones(idx.shape[1], device=mat.device, dtype=mat.dtype)
    scale[idx[0] != idx[1]] = math.sqrt(2.0)
    return vals * scale


def build_cumulative_rotors(
    skew_params: torch.Tensor | None,
    r: int,
    k: int,
    device: torch.device,
    dtype: torch.dtype,
    use_rotors: bool = True,
) -> torch.Tensor:
    """
    Constructs cumulative orthogonal rotation matrices Q_0, ..., Q_{k-1} in SO(r)
    via the bounded Cayley transform:
        A = 2 * tanh(0.5 * (S - S^T)),  R_i = (I - A_i)^{-1} (I + A_i)
        Q_0 = I_r,  Q_ell = Q_{ell-1} R_ell
    """
    I_r = torch.eye(r, device=device, dtype=dtype)
    if not use_rotors or skew_params is None:
        return torch.stack([I_r for _ in range(k)], dim=0)

    A = torch.tanh(0.5 * (skew_params - skew_params.transpose(-1, -2))) * 2.0
    if dtype in (torch.float16, torch.bfloat16):
        A_f = A.float()
        I_f = torch.eye(r, device=device, dtype=torch.float32)
        R_factors = torch.linalg.solve(I_f - A_f, I_f + A_f).to(dtype)
    else:
        R_factors = torch.linalg.solve(I_r - A, I_r + A)
    Q_list, Q_curr = [I_r], I_r
    for i in range(k - 1):
        Q_curr = Q_curr @ R_factors[i]
        Q_list.append(Q_curr)
    return torch.stack(Q_list, dim=0)


class SkewSymmetricGenerator(nn.Module):
    """
    Generates orthogonal rotation matrices R in SO(r) via the Cayley transform:
        R = (I - A)^{-1} (I + A), where A = -A^T in so(r).
    
    This acts as a multi-dimensional generalization of Rotary Position Embeddings (RoPE):
    rotating r-dimensional vectors preserves their Euclidean norms while strictly encoding
    chronological sequence order into subsequent non-commutative matrix products.
    Because A is real skew-symmetric, its eigenvalues are purely imaginary, guaranteeing
    that (I - A) is strictly non-singular with zero probability of division-by-zero.
    """
    def __init__(self, r: int):
        super().__init__()
        self.r = r
        n_skew = r * (r - 1) // 2
        self.skew_params = nn.Parameter(torch.zeros(n_skew))
        rows, cols = torch.triu_indices(r, r, offset=1)
        self.register_buffer("rows", rows)
        self.register_buffer("cols", cols)

    def forward(self) -> torch.Tensor:
        A = torch.zeros(self.r, self.r, device=self.skew_params.device, dtype=self.skew_params.dtype)
        A[self.rows, self.cols] = self.skew_params
        A[self.cols, self.rows] = -self.skew_params
        I = torch.eye(self.r, device=A.device, dtype=A.dtype)
        return torch.linalg.solve(I - A, I + A)
