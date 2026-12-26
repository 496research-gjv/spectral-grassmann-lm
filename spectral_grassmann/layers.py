"""
Configurable Spectral Grassmann Layer and Baseline Layers (Chong GrassmannLM & Transformer).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .rotors import build_cumulative_rotors, vech_iso
from .projectors import (
    tikhonov_push_through,
    tikhonov_ambient_projector,
    tikhonov_bilinear_readout,
    associative_affine_scan,
)


class SpectralGrassmannLayer(nn.Module):
    """
    Spectrally Regularized Grassmann Layer combining:
      1. Multi-scale local windows with SO(r) Cayley rotor transport and push-through Tikhonov projection.
      2. Global multi-slot causal scatter accumulation via parallel associative affine scan.
      3. Gated residual mixing and position-wise feed-forward network.
      4. O(1)-memory recurrent step() for constant-memory autoregressive decoding.
    """
    def __init__(
        self,
        d_model: int = 256,
        r: int = 8,
        k: int = 3,
        window_offsets: tuple[int, ...] = (1, 2, 4, 8, 12, 16),
        num_slots: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.1,
        use_rotors: bool = True,
        use_spectral_map: bool = True,
        routing_mode: str = "dense",
        routing_tau: float = 1.0,
        global_mode: str = "symmetric",
    ):
        super().__init__()
        if routing_mode not in ("dense", "sparse_coord"):
            raise ValueError(f"Unsupported routing_mode: {routing_mode}")
        if routing_mode == "sparse_coord" and d_model % num_slots != 0:
            raise ValueError(f"sparse_coord routing requires d_model ({d_model}) % num_slots ({num_slots}) == 0")
        if global_mode not in ("symmetric", "asymmetric_bilinear"):
            raise ValueError(f"Unsupported global_mode: {global_mode}")

        self.d_model = d_model
        self.r = r
        self.k = k
        self.window_offsets = tuple(window_offsets)
        self.max_shift = max((k - 1) * max(self.window_offsets), 1)
        self.num_slots = num_slots
        self.use_rotors = use_rotors
        self.use_spectral_map = use_spectral_map
        self.routing_mode = routing_mode
        self.routing_tau = routing_tau
        self.global_mode = global_mode
        self.vech_dim = r * (r + 1) // 2
        glob_feat_dim = r if global_mode == "asymmetric_bilinear" else self.vech_dim

        self.W_red = nn.Linear(d_model, r)
        if global_mode == "asymmetric_bilinear":
            self.W_k = nn.Linear(2 * d_model, r)
            self.W_q = nn.Linear(d_model, r)
            self.W_v = nn.Linear(d_model, r)
            self.W_beta = nn.Linear(d_model, num_slots)
        else:
            self.register_parameter("W_k", None)
            self.register_parameter("W_q", None)
            self.register_parameter("W_v", None)
            self.register_parameter("W_beta", None)
        if self.use_rotors:
            self.skew_params = nn.Parameter(torch.randn(k - 1, r, r) * 0.05)
        else:
            self.register_parameter("skew_params", None)

        self.theta_gamma_loc = nn.Parameter(torch.tensor(0.0))
        if self.use_spectral_map:
            self.theta_gamma_glob = nn.Parameter(torch.zeros(num_slots))
        else:
            self.register_parameter("theta_gamma_glob", None)

        if self.num_slots > 1 and self.routing_mode == "dense":
            self.W_pi = nn.Linear(d_model, num_slots)
            self.W_omega = nn.Linear(d_model, num_slots)
            self.register_parameter("g_write", None)
            self.register_parameter("g_read", None)
        elif self.num_slots > 1 and self.routing_mode == "sparse_coord":
            self.register_parameter("W_pi", None)
            self.register_parameter("W_omega", None)
            self.g_write = nn.Parameter(torch.ones(num_slots))
            self.g_read = nn.Parameter(torch.ones(num_slots))
        else:
            self.register_parameter("W_pi", None)
            self.register_parameter("W_omega", None)
            self.register_parameter("g_write", None)
            self.register_parameter("g_read", None)
        self.W_alpha = nn.Linear(d_model, num_slots)

        self.W_proj = nn.Linear(self.vech_dim + glob_feat_dim, d_model)
        self.W_gate = nn.Linear(2 * d_model, d_model)
        self.ln_mix = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.ln_ffn = nn.LayerNorm(d_model)

    def get_rotors(self, dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return build_cumulative_rotors(
            self.skew_params, self.r, self.k, dev, dtype, use_rotors=self.use_rotors
        )

    def _compute_routing(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute write (pi) and read (omega) slot distributions for [B, ..., d_model]."""
        if self.num_slots == 1:
            ones = torch.ones(*h.shape[:-1], 1, device=h.device, dtype=h.dtype)
            return ones, ones
        if self.routing_mode == "sparse_coord":
            d_c = self.d_model // self.num_slots
            pooled = F.silu(h).view(*h.shape[:-1], self.num_slots, d_c).sum(dim=-1)
            scale = 1.0 / (self.routing_tau * math.sqrt(d_c))
            pi = F.softmax(pooled * (self.g_write * scale), dim=-1)
            omega = F.softmax(pooled * (self.g_read * scale), dim=-1)
            return pi, omega
        return F.softmax(self.W_pi(h), dim=-1), F.softmax(self.W_omega(h), dim=-1)

    def _compute_outer(
        self, h: torch.Tensor, z: torch.Tensor, h_prev: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute [B, ..., r, r] rank-1 update and optional query vector q."""
        if self.global_mode == "asymmetric_bilinear":
            if h.dim() == 3:
                h_shift = torch.cat([torch.zeros_like(h[:, :1, :]), h[:, :-1, :]], dim=1)
            else:
                h_shift = h_prev if h_prev is not None else torch.zeros_like(h)
            k = F.normalize(self.W_k(torch.cat([h, h_shift], dim=-1)), p=2, dim=-1)
            q = F.normalize(self.W_q(h), p=2, dim=-1)
            v = F.normalize(self.W_v(h), p=2, dim=-1)
            return v.unsqueeze(-1) * k.unsqueeze(-2), q
        return z.unsqueeze(-1) * z.unsqueeze(-2), None

    def _compute_write_weights(self, h: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
        """Apply optional scalar write gate beta_t = sigmoid(W_beta h) in asymmetric_bilinear mode."""
        if self.global_mode == "asymmetric_bilinear":
            return pi * torch.sigmoid(self.W_beta(h))
        return pi

    def _readout_global(
        self,
        S: torch.Tensor,
        omega: torch.Tensor,
        q: torch.Tensor | None,
        slot_dim: int,
    ) -> torch.Tensor:
        """Read out global slot states for step() (slot_dim=1) or forward() (slot_dim=2)."""
        if self.global_mode == "asymmetric_bilinear":
            fro = torch.clamp(
                S.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1) / math.sqrt(self.r),
                min=1.0,
            )
            M_norm = S / fro
            q_slots = q.unsqueeze(slot_dim).expand(*M_norm.shape[:-2], self.r)
            if self.use_spectral_map:
                view_shape = (1, self.num_slots, 1, 1) if slot_dim == 1 else (1, 1, self.num_slots, 1, 1)
                gamma_j = (F.softplus(self.theta_gamma_glob) + 1e-3).view(*view_shape)
                from spectral_grassmann.triton_kernels import triton_tikhonov_bilinear_readout
                y_slots = triton_tikhonov_bilinear_readout(M_norm, q_slots, gamma_j)
            else:
                y_slots = (M_norm @ q_slots.unsqueeze(-1)).squeeze(-1)
            return torch.sum(omega.unsqueeze(-1) * y_slots, dim=slot_dim)

        tr = torch.clamp(
            torch.diagonal(S, dim1=-2, dim2=-1).sum(-1, keepdim=True).unsqueeze(-1) / self.r,
            min=1.0,
        )
        S_norm = S / tr
        if self.use_spectral_map:
            view_shape = (1, self.num_slots, 1, 1) if slot_dim == 1 else (1, 1, self.num_slots, 1, 1)
            gamma_j = (F.softplus(self.theta_gamma_glob) + 1e-3).view(*view_shape)
            P_slots = tikhonov_ambient_projector(S_norm, gamma_j)
        else:
            P_slots = S_norm
        P_glob = torch.sum(omega.unsqueeze(-1).unsqueeze(-1) * P_slots, dim=slot_dim)
        return vech_iso(P_glob)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> dict[str, torch.Tensor]:
        """
        Initializes the fixed O(1)-memory recurrent state for autoregressive decoding:
          - z_ring: [B, max_shift, r] ring buffer of recent reduced token embeddings
          - S:      [B, J, r, r] multi-slot PSD scatter matrices
        """
        state = {
            "z_ring": torch.zeros(batch_size, self.max_shift, self.r, device=device, dtype=dtype),
            "S": torch.zeros(batch_size, self.num_slots, self.r, self.r, device=device, dtype=dtype),
        }
        if self.global_mode == "asymmetric_bilinear":
            state["h_prev"] = torch.zeros(batch_size, self.d_model, device=device, dtype=dtype)
        return state

    def step(
        self, h_t: torch.Tensor, state: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Executes a single causal decoding step in O(1) time and O(1) memory.
        Args:
            h_t: [B, D] or [B, 1, D] hidden representation at current step t
            state: dict with 'z_ring' ([B, max_shift, r]) and 'S' ([B, J, r, r])
        Returns:
            out_t: [B, D] or [B, 1, D] updated representation (matching input rank)
            new_state: updated O(1) state dict
        """
        squeeze_seq = False
        if h_t.dim() == 3:
            assert h_t.size(1) == 1, "step() expects a single token (seq_len=1)"
            h_t = h_t.squeeze(1)
            squeeze_seq = True

        B_sz = h_t.size(0)
        z_ring = state["z_ring"]
        S_prev = state["S"]

        z_t = F.normalize(self.W_red(h_t), p=2, dim=-1)
        Q = self.get_rotors(h_t.device, h_t.dtype)

        # 1. Local Rotor Window from O(1) Ring Buffer
        loc_accum = torch.zeros(B_sz, 1, self.vech_dim, device=h_t.device, dtype=h_t.dtype)
        gamma_loc = F.softplus(self.theta_gamma_loc) + 1e-3

        for delta in self.window_offsets:
            cols = []
            for ell in range(self.k):
                shift = ell * delta
                z_s = z_t if shift == 0 else z_ring[:, -shift, :]
                cols.append(torch.matmul(z_s, Q[ell].transpose(-1, -2)))
            Z_tilde = torch.stack(cols, dim=-1).unsqueeze(1)  # [B, 1, r, k]

            if self.use_spectral_map:
                P_loc = tikhonov_push_through(Z_tilde, gamma_loc)
            else:
                cov = Z_tilde @ Z_tilde.transpose(-1, -2)
                tr = torch.clamp(
                    torch.diagonal(cov, dim1=-2, dim2=-1).sum(-1, keepdim=True).unsqueeze(-1) / self.r,
                    min=1.0,
                )
                P_loc = cov / tr
            loc_accum = loc_accum + vech_iso(P_loc)

        loc_features = (loc_accum / len(self.window_offsets)).squeeze(1)
        new_z_ring = torch.cat([z_ring[:, 1:, :], z_t.unsqueeze(1)], dim=1)

        # 2. Global Multi-Slot O(1) Affine Recurrence Update
        pi_t, omega_t = self._compute_routing(h_t)

        alpha_t = 0.999 * torch.sigmoid(self.W_alpha(h_t))
        outer_t, q_t = self._compute_outer(h_t, z_t, h_prev=state.get("h_prev"))
        w_t = self._compute_write_weights(h_t, pi_t)
        S_curr = (
            alpha_t.unsqueeze(-1).unsqueeze(-1) * S_prev
            + w_t.unsqueeze(-1).unsqueeze(-1) * outer_t.unsqueeze(1)
        )

        # 3. Global Readout Operator
        glob_features = self._readout_global(S_curr, omega_t, q_t, slot_dim=1)

        # 4. Gating & FFN
        g_t = self.W_proj(torch.cat([loc_features, glob_features], dim=-1))
        gate = torch.sigmoid(self.W_gate(torch.cat([h_t, g_t], dim=-1)))
        H_mix = self.ln_mix(gate * h_t + (1.0 - gate) * g_t)
        out_t = self.ln_ffn(H_mix + self.ffn(H_mix))

        if squeeze_seq:
            out_t = out_t.unsqueeze(1)
        next_state = {"z_ring": new_z_ring, "S": S_curr}
        if self.global_mode == "asymmetric_bilinear":
            next_state["h_prev"] = h_t
        return out_t, next_state

    def _build_final_state(
        self, H: torch.Tensor, z: torch.Tensor, S_scan: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        B_sz, L, _ = H.shape
        if self.max_shift == 0:
            z_ring = z.new_zeros(B_sz, 0, self.r)
        elif L >= self.max_shift:
            z_ring = z[:, -self.max_shift :, :].contiguous()
        else:
            pad = z.new_zeros(B_sz, self.max_shift - L, self.r)
            z_ring = torch.cat([pad, z], dim=1)
        state = {
            "z_ring": z_ring,
            "S": S_scan[:, -1].contiguous(),
        }
        if self.global_mode == "asymmetric_bilinear":
            state["h_prev"] = H[:, -1].contiguous()
        return state

    def _forward_impl(
        self, H: torch.Tensor, return_state: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B_sz, L, _ = H.shape
        z = F.normalize(self.W_red(H), p=2, dim=-1)
        Q = self.get_rotors(H.device, H.dtype)

        # 1. Multi-Scale Local Rotor Window
        loc_accum = torch.zeros(B_sz, L, self.vech_dim, device=H.device, dtype=H.dtype)
        gamma_loc = F.softplus(self.theta_gamma_loc) + 1e-3

        for delta in self.window_offsets:
            cols = []
            for ell in range(self.k):
                shift = ell * delta
                if shift == 0:
                    z_s = z
                elif shift < L:
                    pad = torch.zeros(B_sz, shift, self.r, device=H.device, dtype=H.dtype)
                    z_s = torch.cat([pad, z[:, :-shift, :]], dim=1)
                else:
                    z_s = torch.zeros_like(z)
                cols.append(torch.matmul(z_s, Q[ell].transpose(-1, -2)))
            Z_tilde = torch.stack(cols, dim=-1)

            if self.use_spectral_map:
                P_loc = tikhonov_push_through(Z_tilde, gamma_loc)
            else:
                cov = Z_tilde @ Z_tilde.transpose(-1, -2)
                tr = torch.clamp(
                    torch.diagonal(cov, dim1=-2, dim2=-1).sum(-1, keepdim=True).unsqueeze(-1) / self.r,
                    min=1.0,
                )
                P_loc = cov / tr
            loc_accum = loc_accum + vech_iso(P_loc)

        loc_features = loc_accum / len(self.window_offsets)

        # 2. Global Multi-Slot Recurrent Scan
        pi, omega = self._compute_routing(H)

        alpha = 0.999 * torch.sigmoid(self.W_alpha(H))
        outer, q = self._compute_outer(H, z)
        w = self._compute_write_weights(H, pi)
        B_step = w.unsqueeze(-1).unsqueeze(-1) * outer.unsqueeze(2)

        S_scan = associative_affine_scan(alpha, B_step)

        # 3. Global Readout Operator
        glob_features = self._readout_global(S_scan, omega, q, slot_dim=2)

        # 4. Gating & FFN
        g_t = self.W_proj(torch.cat([loc_features, glob_features], dim=-1))
        gate = torch.sigmoid(self.W_gate(torch.cat([H, g_t], dim=-1)))
        H_mix = self.ln_mix(gate * H + (1.0 - gate) * g_t)
        out = self.ln_ffn(H_mix + self.ffn(H_mix))
        if return_state:
            return out, self._build_final_state(H, z, S_scan)
        return out

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(H, return_state=False)

    def forward_with_state(
        self, H: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self._forward_impl(H, return_state=True)


class ChongGrassmannLayer(nn.Module):
    """
    Baseline Pairwise Plucker Grassmann Layer (Chong, 2025).
    Maps pairs (z_t, z_{t-delta}) to Gr(2, r) via exterior wedge products.
    """
    def __init__(
        self,
        d_model: int = 256,
        r: int = 32,
        window_offsets: tuple[int, ...] = (1, 2, 4, 8, 12, 16),
        d_ff: int = 1024,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.r = r
        self.offsets = tuple(window_offsets)
        self.plucker_dim = r * (r - 1) // 2
        self.W_red = nn.Linear(d_model, r)
        self.W_plu = nn.Linear(self.plucker_dim, d_model)
        self.W_gate = nn.Linear(2 * d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.ln_mix = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.ln_ffn = nn.LayerNorm(d_model)

        idx = torch.triu_indices(r, r, offset=1)
        self.register_buffer("idx_i", idx[0])
        self.register_buffer("idx_j", idx[1])

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        B, L, _ = H.shape
        z = F.normalize(self.W_red(H), p=2, dim=-1)
        geom_accum = torch.zeros(B, L, self.plucker_dim, device=H.device, dtype=H.dtype)

        for delta in self.offsets:
            if delta < L:
                pad = torch.zeros(B, delta, self.r, device=H.device, dtype=H.dtype)
                z_prev = torch.cat([pad, z[:, :-delta, :]], dim=1)
            else:
                z_prev = torch.zeros_like(z)

            p = z[..., self.idx_i] * z_prev[..., self.idx_j] - z[..., self.idx_j] * z_prev[..., self.idx_i]
            p_norm = p / torch.clamp(torch.norm(p, dim=-1, keepdim=True), min=1e-6)
            geom_accum = geom_accum + p_norm

        p_avg = geom_accum / len(self.offsets)
        g_t = self.drop(self.W_plu(p_avg))
        gate = torch.sigmoid(self.W_gate(torch.cat([H, g_t], dim=-1)))
        H_mix = self.ln_mix(gate * H + (1.0 - gate) * g_t)
        return self.ln_ffn(H_mix + self.ffn(H_mix))


class TransformerDecoderLayer(nn.Module):
    """
    Standard Pre/Post-LN Causal Transformer Decoder Layer (Vaswani et al. / Chong Baseline Spec).
    """
    def __init__(self, d_model: int = 256, n_heads: int = 4, d_ff: int = 1024, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(d_model)

    def _project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        n_heads = self.attn.num_heads
        head_dim = D // n_heads
        qkv = F.linear(x, self.attn.in_proj_weight, self.attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, L, n_heads, head_dim).transpose(1, 2)
        k = k.view(B, L, n_heads, head_dim).transpose(1, 2)
        v = v.view(B, L, n_heads, head_dim).transpose(1, 2)
        return q, k, v

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> dict[str, torch.Tensor]:
        n_heads = self.attn.num_heads
        head_dim = self.attn.embed_dim // n_heads
        return {
            "k": torch.empty(batch_size, n_heads, 0, head_dim, device=device, dtype=dtype),
            "v": torch.empty(batch_size, n_heads, 0, head_dim, device=device, dtype=dtype),
        }

    def step(
        self, x_t: torch.Tensor, state: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        squeeze_seq = False
        if x_t.dim() == 2:
            x_t = x_t.unsqueeze(1)
            squeeze_seq = True
        assert x_t.size(1) == 1, "step() expects a single token (seq_len=1)"

        q_t, k_t, v_t = self._project_qkv(x_t)
        k_cache = torch.cat([state["k"].to(k_t.dtype), k_t], dim=2)
        v_cache = torch.cat([state["v"].to(v_t.dtype), v_t], dim=2)

        attn_out = F.scaled_dot_product_attention(q_t, k_cache, v_cache, is_causal=False)
        B, n_heads, _, head_dim = attn_out.shape
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, 1, n_heads * head_dim)
        attn_out = self.attn.out_proj(attn_out)

        x = self.ln1(x_t + attn_out)
        out = self.ln2(x + self.ffn(x))
        if squeeze_seq:
            out = out.squeeze(1)
        return out, {"k": k_cache, "v": v_cache}

    def forward_with_state(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _, k, v = self._project_qkv(x)
        return self.forward(x), {"k": k, "v": v}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.size(1)
        mask = torch.triu(torch.full((L, L), float("-inf"), device=x.device), diagonal=1)
        attn_out, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        x = self.ln1(x + self.drop(attn_out))
        return self.ln2(x + self.ffn(x))


class CausalGQADecoderLayer(nn.Module):
    """Causal Transformer decoder layer with Grouped-Query Attention (GQA) for skinny KV cache."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, n_kv_heads: int = 1, d_ff: int = 1024):
        super().__init__()
        if d_model % n_heads != 0 or n_heads % n_kv_heads != 0:
            raise ValueError(f"Invalid GQA dims: d_model={d_model}, n_heads={n_heads}, n_kv_heads={n_kv_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)

    def _project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> dict[str, torch.Tensor]:
        return {
            "k": torch.empty(batch_size, self.n_kv_heads, 0, self.head_dim, device=device, dtype=dtype),
            "v": torch.empty(batch_size, self.n_kv_heads, 0, self.head_dim, device=device, dtype=dtype),
        }

    def step(
        self, x_t: torch.Tensor, state: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        squeeze_seq = False
        if x_t.dim() == 2:
            x_t = x_t.unsqueeze(1)
            squeeze_seq = True
        assert x_t.size(1) == 1, "step() expects a single token (seq_len=1)"

        q_t, k_t, v_t = self._project_qkv(x_t)
        k_cache = torch.cat([state["k"].to(k_t.dtype), k_t], dim=2)
        v_cache = torch.cat([state["v"].to(v_t.dtype), v_t], dim=2)

        k_exp = k_cache.repeat_interleave(self.n_rep, dim=1)
        v_exp = v_cache.repeat_interleave(self.n_rep, dim=1)
        attn_out = F.scaled_dot_product_attention(q_t, k_exp, v_exp, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(x_t.size(0), 1, self.d_model)
        x = self.ln1(x_t + self.out_proj(attn_out))
        out = self.ln2(x + self.ffn(x))
        if squeeze_seq:
            out = out.squeeze(1)
        return out, {"k": k_cache, "v": v_cache}

    def forward_with_state(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _, k, v = self._project_qkv(x)
        return self.forward(x), {"k": k, "v": v}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        q, k, v = self._project_qkv(x)
        k_exp = k.repeat_interleave(self.n_rep, dim=1)
        v_exp = v.repeat_interleave(self.n_rep, dim=1)
        attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, self.d_model)
        x = self.ln1(x + self.out_proj(attn_out))
        return self.ln2(x + self.ffn(x))
