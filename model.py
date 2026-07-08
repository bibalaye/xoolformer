"""
XoolFormer — Transformer decoder-only codé à la main (façon GPT-2, pre-norm).

Tout est implémenté avec des briques de base PyTorch (Linear, LayerNorm,
Embedding) — AUCUN nn.Transformer, nn.MultiheadAttention, etc.

Architecture :
    tokens -> Embedding + PositionalEncoding
           -> N x [ LayerNorm -> MultiHeadAttention (masque causal) -> +résiduel
                    LayerNorm -> FeedForward                        -> +résiduel ]
           -> LayerNorm final
           -> Projection vocabulaire (logits)
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class XoolConfig:
    vocab_size: int
    block_size: int = 128   # longueur max de contexte
    n_layer: int = 4        # nombre de blocs Transformer
    n_head: int = 4         # nombre de têtes d'attention
    n_embd: int = 128       # dimension des embeddings (d_model)
    dropout: float = 0.1


# ---------------------------------------------------------------------------
# 1. Scaled dot-product attention — le coeur du système
#    softmax(Q Kᵀ / √d_k) · V
# ---------------------------------------------------------------------------
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """
    q, k, v : (B, n_head, T, d_k)
    mask    : (1, 1, T, T) — True/1 aux positions autorisées
    """
    d_k = q.size(-1)
    # (B, h, T, d_k) @ (B, h, d_k, T) -> (B, h, T, T)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)

    if mask is not None:
        # Les positions futures reçoivent -inf -> softmax les met à ~0
        scores = scores.masked_fill(mask == 0, float("-inf"))

    attn = F.softmax(scores, dim=-1)  # chaque ligne somme à 1
    if dropout is not None:
        attn = dropout(attn)

    # Moyenne pondérée des valeurs : (B, h, T, T) @ (B, h, T, d_k)
    return attn @ v, attn


# ---------------------------------------------------------------------------
# 2. Multi-head attention — têtes en parallèle + projection de sortie
# ---------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, config: XoolConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.d_k = config.n_embd // config.n_head

        # Projections Q, K, V (une seule matrice chacune, découpée en têtes)
        self.w_q = nn.Linear(config.n_embd, config.n_embd)
        self.w_k = nn.Linear(config.n_embd, config.n_embd)
        self.w_v = nn.Linear(config.n_embd, config.n_embd)
        self.w_o = nn.Linear(config.n_embd, config.n_embd)  # projection de sortie
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Masque causal : matrice triangulaire inférieure (1 = autorisé)
        # tril[i, j] = 1 si j <= i -> la position i ne voit que le passé
        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.shape  # batch, longueur de séquence, n_embd

        # Projeter puis découper en têtes : (B, T, C) -> (B, n_head, T, d_k)
        q = self.w_q(x).view(B, T, self.n_head, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_head, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_head, self.d_k).transpose(1, 2)

        # Attention avec masque causal tronqué à T
        out, _ = scaled_dot_product_attention(
            q, k, v,
            mask=self.causal_mask[:, :, :T, :T],
            dropout=self.attn_dropout,
        )

        # Recoller les têtes : (B, n_head, T, d_k) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.w_o(out))


# ---------------------------------------------------------------------------
# 3. Feed-forward — Linear -> GELU -> Linear (expansion x4 classique)
# ---------------------------------------------------------------------------
class FeedForward(nn.Module):
    def __init__(self, config: XoolConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# 4. Bloc Transformer — pre-norm (façon GPT-2) : x + f(LayerNorm(x))
# ---------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, config: XoolConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = MultiHeadAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.ffn = FeedForward(config)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # Add & Norm (pre-norm) — attention
        x = x + self.ffn(self.ln2(x))   # Add & Norm (pre-norm) — feed-forward
        return x


# ---------------------------------------------------------------------------
# 5. Positional encoding sinusoïdal (comme "Attention Is All You Need")
# ---------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, config: XoolConfig):
        super().__init__()
        pe = torch.zeros(config.block_size, config.n_embd)
        position = torch.arange(0, config.block_size).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, config.n_embd, 2).float()
            * (-math.log(10000.0) / config.n_embd)
        )
        pe[:, 0::2] = torch.sin(position * div_term)  # dimensions paires
        pe[:, 1::2] = torch.cos(position * div_term)  # dimensions impaires
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, block_size, n_embd)

    def forward(self, x):
        # x : (B, T, n_embd) — on ajoute les positions 0..T-1
        return x + self.pe[:, : x.size(1)]


# ---------------------------------------------------------------------------
# 6. Le modèle complet
# ---------------------------------------------------------------------------
class XoolFormer(nn.Module):
    def __init__(self, config: XoolConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_enc = PositionalEncoding(config)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(config.n_embd)
        # Tête de sortie : projection vers le vocabulaire
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying : la tête partage les poids de l'embedding (comme GPT-2)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx, targets=None):
        """
        idx     : (B, T) — indices des tokens
        targets : (B, T) — tokens suivants attendus (pour l'entraînement)
        """
        x = self.tok_emb(idx)          # (B, T, n_embd)
        x = self.pos_enc(x)            # + positions
        x = self.drop(x)
        for block in self.blocks:      # N blocs empilés
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)       # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy sur toutes les positions
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None):
        """
        Génération autorégressive.
        - temperature -> 0  : quasi-greedy (déterministe)
        - temperature = 1.0 : distribution brute
        - top_k             : ne garder que les k tokens les plus probables
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Tronquer au contexte max
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)  # dernier pas de temps

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # échantillonnage
            idx = torch.cat([idx, next_id], dim=1)
        return idx

    @torch.no_grad()
    def generate_greedy(self, idx, max_new_tokens: int):
        """Greedy : toujours prendre le token le plus probable (argmax)."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
