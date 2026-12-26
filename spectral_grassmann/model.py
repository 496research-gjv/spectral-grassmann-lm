"""
Language Models: SpectralGrassmannLM, ChongGrassmannLM, and TransformerLM.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import (
    SpectralGrassmannLayer,
    ChongGrassmannLayer,
    TransformerDecoderLayer,
)


class SpectralGrassmannLM(nn.Module):
    """
    SpectralGrassmannLM Language Model.
    Supports:
      - Full factorial (2^3) ablation flags:
          * use_rotors: SO(r) Cayley rotor transport vs. identity transport
          * num_slots: J=8 multi-slot routing vs. J=1 single-slot state
          * use_spectral_map: Tikhonov projector P_gamma vs. raw trace-normalized covariance
          * use_final_ln: Includes final LayerNorm ln_f (default True -> 11,923,958 params for M0_Full;
                          False -> 11,923,446 params as in the 3-way Table 1 run)
      - Constant O(1)-memory autoregressive decoding via init_state(), step(), and generate().
    """
    def __init__(
        self,
        vocab_sz: int,
        d_model: int = 256,
        n_layers: int = 6,
        r: int = 8,
        k: int = 3,
        window_offsets: tuple[int, ...] = (1, 2, 4, 8, 12, 16),
        num_slots: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.1,
        use_rotors: bool = True,
        use_spectral_map: bool = True,
        use_final_ln: bool = True,
        routing_mode: str = "dense",
        global_mode: str = "symmetric",
    ):
        super().__init__()
        self.vocab_sz = vocab_sz
        self.d_model = d_model
        self.n_layers = n_layers
        self.embed = nn.Embedding(vocab_sz, d_model)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            SpectralGrassmannLayer(
                d_model=d_model,
                r=r,
                k=k,
                window_offsets=window_offsets,
                num_slots=num_slots,
                d_ff=d_ff,
                dropout=dropout,
                use_rotors=use_rotors,
                use_spectral_map=use_spectral_map,
                routing_mode=routing_mode,
                global_mode=global_mode,
            )
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model) if use_final_ln else nn.Identity()
        self.head = nn.Linear(d_model, vocab_sz, bias=False)
        self.head.weight = self.embed.weight

    def init_state(
        self, batch_size: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> list[dict[str, torch.Tensor]]:
        """
        Initializes the constant O(1)-memory recurrent state across all layers.
        """
        if device is None:
            device = self.embed.weight.device
        if dtype is None:
            dtype = self.embed.weight.dtype
        return [layer.init_state(batch_size, device=device, dtype=dtype) for layer in self.layers]

    def step(
        self, idx_t: torch.Tensor, states: list[dict[str, torch.Tensor]]
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        """
        Executes a single causal decoding step in O(1) time and O(1) memory.
        Args:
            idx_t: [B] or [B, 1] token indices at step t
            states: list of per-layer O(1) state dicts from init_state() or previous step()
        Returns:
            logits_t: [B, V] or [B, 1, V] vocabulary logits (matching input rank)
            new_states: updated per-layer O(1) state dicts
        """
        squeeze_seq = False
        if idx_t.dim() == 2:
            assert idx_t.size(1) == 1, "step() expects a single token step (seq_len=1)"
            idx_t = idx_t.squeeze(1)
            squeeze_seq = True

        h_t = self.drop(self.embed(idx_t))
        new_states = []
        for layer, st in zip(self.layers, states):
            h_t, next_st = layer.step(h_t, st)
            new_states.append(next_st)
        logits_t = self.head(self.ln_f(h_t))
        if squeeze_seq:
            logits_t = logits_t.unsqueeze(1)
        return logits_t, new_states

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """
        Autoregressive sequence generation using constant O(1) recurrent state memory
        (no growing KV-cache).
        Args:
            prompt_ids: [B, L_prompt] input token indices
            max_new_tokens: number of tokens to generate
            temperature: sampling temperature (0.0 for greedy argmax)
            top_k: optional top-k filtering
        Returns:
            generated: [B, L_prompt + max_new_tokens] full token sequence
        """
        was_training = self.training
        self.eval()
        B, L_prompt = prompt_ids.shape
        states = self.init_state(B, device=prompt_ids.device, dtype=self.embed.weight.dtype)

        # Prefill O(1) state across prompt tokens
        logits_t = None
        for t in range(L_prompt):
            logits_t, states = self.step(prompt_ids[:, t], states)

        generated = [prompt_ids]
        for _ in range(max_new_tokens):
            if temperature <= 0.0:
                next_token = torch.argmax(logits_t, dim=-1, keepdim=True)
            else:
                scaled_logits = logits_t / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(scaled_logits, min(top_k, scaled_logits.size(-1)))
                    scaled_logits = scaled_logits.masked_fill(scaled_logits < v[:, [-1]], float("-inf"))
                probs = F.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            generated.append(next_token)
            logits_t, states = self.step(next_token.squeeze(1), states)

        if was_training:
            self.train()
        return torch.cat(generated, dim=1)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.embed(idx))
        for layer in self.layers:
            x = layer(x)
        x = self.ln_f(x)
        return self.head(x)


class ChongGrassmannLM(nn.Module):
    """
    Pairwise Plucker Grassmann Flow Language Model (Chong, 2025 baseline).
    """
    def __init__(
        self,
        vocab_sz: int,
        d_model: int = 256,
        n_layers: int = 6,
        r: int = 32,
        block_sz: int = 128,
        window_offsets: tuple[int, ...] = (1, 2, 4, 8, 12, 16),
        d_ff: int = 1024,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_sz, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, block_sz, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            ChongGrassmannLayer(
                d_model=d_model,
                r=r,
                window_offsets=window_offsets,
                d_ff=d_ff,
                dropout=dropout,
            )
            for _ in range(n_layers)
        ])
        self.head = nn.Linear(d_model, vocab_sz, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.embed(x) + self.pos_embed[:, :x.size(1), :])
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


class TransformerLM(nn.Module):
    """
    Standard Causal Transformer Language Model Baseline.
    """
    def __init__(
        self,
        vocab_sz: int,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 4,
        block_sz: int = 128,
        d_ff: int = 1024,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_sz, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, block_sz, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.head = nn.Linear(d_model, vocab_sz, bias=False)
        self.head.weight = self.embed.weight

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> list[dict[str, torch.Tensor]]:
        return [layer.init_state(batch_size, device, dtype) for layer in self.layers]

    def step(
        self, tok_t: torch.Tensor, pos: int, states: list[dict[str, torch.Tensor]]
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        if tok_t.dim() == 1:
            tok_t = tok_t.unsqueeze(1)
        pos_idx = min(pos, self.pos_embed.size(1) - 1)
        h = self.embed(tok_t) + self.pos_embed[:, pos_idx : pos_idx + 1, :]
        new_states = []
        for layer, st in zip(self.layers, states):
            h, st_new = layer.step(h, st)
            new_states.append(st_new)
        return self.head(h.squeeze(1)), new_states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.embed(x) + self.pos_embed[:, :x.size(1), :])
        for layer in self.layers:
            h = layer(h)
        return self.head(h)
