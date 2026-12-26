"""
Tikhonov spectral projectors, push-through Gram matrix inversion, and parallel associative affine scans.
"""
import math
import torch


def tikhonov_push_through(Z: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """
    Evaluates P_gamma(Z Z^T) = Z (Z^T Z + gamma I_k)^{-1} Z^T via the Push-Through Identity.
    
    This is the dual kernel formulation of Ridge Regression (Woodbury Identity corollary):
    instead of inverting an ambient [r, r] feature covariance matrix, it inverts a compact
    [k, k] sample Gram matrix (e.g., 3 x 3 vs 8 x 8), reducing FLOPs by ~20x and guaranteeing
    numerical stability via the diagonal gamma * I_k ridge regularization.
    
    Args:
        Z: [B, L, r, k] local context frame
        gamma: scalar regularization parameter (> 0), mapping eigenvalues via lambda / (lambda + gamma)
    Returns:
        P_loc: [B, L, r, r] regularized projector in Sym_r^+(R), bounded in [0, I_r)
    """
    k = Z.size(-1)
    orig_dtype = Z.dtype
    Z_f = Z.float() if orig_dtype in (torch.float16, torch.bfloat16) else Z
    gamma_f = gamma.float() if orig_dtype in (torch.float16, torch.bfloat16) else gamma
    I_k = torch.eye(k, device=Z.device, dtype=Z_f.dtype)
    gram = Z_f.transpose(-1, -2) @ Z_f + gamma_f * I_k
    P_loc = Z_f @ torch.linalg.solve(gram, Z_f.transpose(-1, -2))
    P_loc = 0.5 * (P_loc + P_loc.transpose(-1, -2))
    return P_loc.to(orig_dtype)


def tikhonov_ambient_projector(S: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """
    Evaluates P_gamma(S) = S (S + gamma I_r)^{-1} on an r x r scatter accumulator.
    """
    r = S.size(-1)
    orig_dtype = S.dtype
    S_f = S.float() if orig_dtype in (torch.float16, torch.bfloat16) else S
    gamma_f = gamma.float() if orig_dtype in (torch.float16, torch.bfloat16) else gamma
    I_r = torch.eye(r, device=S.device, dtype=S_f.dtype)
    P = torch.linalg.solve(S_f + gamma_f * I_r, S_f)
    P = 0.5 * (P + P.transpose(-1, -2))
    return P.to(orig_dtype)


def tikhonov_bilinear_readout(
    M: torch.Tensor, q: torch.Tensor, gamma: torch.Tensor
) -> torch.Tensor:
    """
    Evaluates y = M (M^T M + gamma I_{d_k})^{-1} q with FP32 upcasting under FP16/BF16.
    Args:
        M: [..., d_v, d_k] bilinear state accumulator
        q: [..., d_k] query vector
        gamma: broadcastable ridge regularization scalar/tensor > 0
    Returns:
        y: [..., d_v] retrieved value vector
    """
    d_k = M.size(-1)
    orig_dtype = M.dtype
    upcast = orig_dtype in (torch.float16, torch.bfloat16)
    M_f = M.float() if upcast else M
    q_f = q.float() if upcast else q
    gamma_f = gamma.float() if upcast else gamma
    I_k = torch.eye(d_k, device=M.device, dtype=M_f.dtype)
    gram = M_f.transpose(-1, -2) @ M_f + gamma_f * I_k
    u = torch.linalg.solve(gram, q_f.unsqueeze(-1))
    return (M_f @ u).squeeze(-1).to(orig_dtype)


def associative_affine_scan(alpha: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    O(log L) parallel prefix scan for the affine matrix recurrence:
        S_t = alpha_t * S_{t-1} + B_t
    Args:
        alpha: [B_sz, L, J] scalar decay gates in (0, 1)
        B: [B_sz, L, J, r, r] rank-1 outer-product increments
    Returns:
        S_scan: [B_sz, L, J, r, r] causal scatter accumulator states
    """
    L = alpha.shape[1]
    a_curr = alpha.unsqueeze(-1).unsqueeze(-1)
    b_curr = B
    num_steps = int(math.ceil(math.log2(max(L, 1))))
    for step in range(num_steps):
        offset = 1 << step
        if offset >= L:
            break
        a_left, b_left = a_curr[:, :-offset], b_curr[:, :-offset]
        a_right, b_right = a_curr[:, offset:], b_curr[:, offset:]
        b_curr = torch.cat([b_curr[:, :offset], a_right * b_left + b_right], dim=1)
        a_curr = torch.cat([a_curr[:, :offset], a_right * a_left], dim=1)
    return b_curr
