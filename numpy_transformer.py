"""
XoolFormer BONUS — Mini-transformer en NumPy pur, backprop écrite à la main.

Aucun autograd : chaque couche implémente forward() ET backward().
C'est la meilleure façon de comprendre ce que PyTorch fait pour vous.

Version volontairement minimale :
  - 1 bloc transformer, 1 tête d'attention (multi-head = même chose en parallèle)
  - pre-norm, résiduelles, ReLU dans le FFN (dérivée plus simple que GELU)
  - SGD simple (Adam est dans train.py côté PyTorch)

Rappels de dérivation clés :
  - softmax : dL/dx_i = s_i * (dL/ds_i - Σ_j dL/ds_j * s_j)
  - matmul  C = A @ B : dA = dC @ Bᵀ, dB = Aᵀ @ dC
  - résiduelle y = x + f(x) : le gradient s'additionne sur les deux branches

Usage :
    python numpy_transformer.py
"""

import numpy as np

rng = np.random.default_rng(1337)


# ---------------------------------------------------------------------------
# Fonctions de base : forward + backward
# ---------------------------------------------------------------------------
def softmax(x, axis=-1):
    # Soustraire le max pour la stabilité numérique
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def softmax_backward(dout, s, axis=-1):
    """dL/dx à partir de dL/ds, où s = softmax(x)."""
    return s * (dout - (dout * s).sum(axis=axis, keepdims=True))


class Linear:
    """y = x @ W + b, avec gradients à la main."""

    def __init__(self, d_in, d_out):
        # Init Xavier
        self.W = rng.normal(0, np.sqrt(2.0 / (d_in + d_out)), (d_in, d_out))
        self.b = np.zeros(d_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x  # mémoriser pour le backward
        return x @ self.W + self.b

    def backward(self, dout):
        # dout : (..., d_out) — aplatir les dimensions de batch
        x2d = self.x.reshape(-1, self.x.shape[-1])
        d2d = dout.reshape(-1, dout.shape[-1])
        self.dW = x2d.T @ d2d           # dW = xᵀ @ dout
        self.db = d2d.sum(axis=0)       # db = somme de dout
        return dout @ self.W.T          # dx = dout @ Wᵀ

    def step(self, lr):
        self.W -= lr * self.dW
        self.b -= lr * self.db


class LayerNorm:
    """Normalise sur la dernière dimension : (x - μ) / σ * γ + β."""

    def __init__(self, d):
        self.gamma = np.ones(d)
        self.beta = np.zeros(d)
        self.eps = 1e-5

    def forward(self, x):
        self.mu = x.mean(axis=-1, keepdims=True)
        self.var = x.var(axis=-1, keepdims=True)
        self.std = np.sqrt(self.var + self.eps)
        self.xhat = (x - self.mu) / self.std
        return self.gamma * self.xhat + self.beta

    def backward(self, dout):
        D = dout.shape[-1]
        self.dgamma = (dout * self.xhat).reshape(-1, D).sum(axis=0)
        self.dbeta = dout.reshape(-1, D).sum(axis=0)
        # Dérivée classique de LayerNorm
        dxhat = dout * self.gamma
        dx = (
            dxhat
            - dxhat.mean(axis=-1, keepdims=True)
            - self.xhat * (dxhat * self.xhat).mean(axis=-1, keepdims=True)
        ) / self.std
        return dx

    def step(self, lr):
        self.gamma -= lr * self.dgamma
        self.beta -= lr * self.dbeta


# ---------------------------------------------------------------------------
# Attention causale à une tête — forward + backward
# ---------------------------------------------------------------------------
class CausalSelfAttention:
    def __init__(self, d):
        self.d = d
        self.w_q = Linear(d, d)
        self.w_k = Linear(d, d)
        self.w_v = Linear(d, d)
        self.w_o = Linear(d, d)

    def forward(self, x):
        T = x.shape[1]
        self.q = self.w_q.forward(x)  # (B, T, d)
        self.k = self.w_k.forward(x)
        self.v = self.w_v.forward(x)

        # scores = Q Kᵀ / √d, masqués (futur -> -inf)
        scores = self.q @ self.k.transpose(0, 2, 1) / np.sqrt(self.d)
        mask = np.triu(np.ones((T, T)), k=1).astype(bool)  # au-dessus de la diagonale
        scores = np.where(mask, -1e9, scores)

        self.attn = softmax(scores, axis=-1)   # (B, T, T)
        out = self.attn @ self.v               # (B, T, d)
        return self.w_o.forward(out)

    def backward(self, dout):
        # Remonter la projection de sortie
        d_att_out = self.w_o.backward(dout)                    # (B, T, d)

        # out = attn @ v
        d_attn = d_att_out @ self.v.transpose(0, 2, 1)          # (B, T, T)
        d_v = self.attn.transpose(0, 2, 1) @ d_att_out          # (B, T, d)

        # attn = softmax(scores) — le masque n'a pas de gradient
        d_scores = softmax_backward(d_attn, self.attn)          # (B, T, T)
        d_scores /= np.sqrt(self.d)

        # scores = q @ kᵀ
        d_q = d_scores @ self.k                                 # (B, T, d)
        d_k = d_scores.transpose(0, 2, 1) @ self.q              # (B, T, d)

        # Remonter les trois projections, sommer les gradients vers x
        dx = self.w_q.backward(d_q) + self.w_k.backward(d_k) + self.w_v.backward(d_v)
        return dx

    def step(self, lr):
        for layer in (self.w_q, self.w_k, self.w_v, self.w_o):
            layer.step(lr)


# ---------------------------------------------------------------------------
# Feed-forward : Linear -> ReLU -> Linear
# ---------------------------------------------------------------------------
class FeedForward:
    def __init__(self, d):
        self.fc1 = Linear(d, 4 * d)
        self.fc2 = Linear(4 * d, d)

    def forward(self, x):
        self.h = self.fc1.forward(x)
        self.h_relu = np.maximum(0, self.h)   # ReLU
        return self.fc2.forward(self.h_relu)

    def backward(self, dout):
        dh_relu = self.fc2.backward(dout)
        dh = dh_relu * (self.h > 0)           # dérivée de ReLU : 1 si h > 0
        return self.fc1.backward(dh)

    def step(self, lr):
        self.fc1.step(lr)
        self.fc2.step(lr)


# ---------------------------------------------------------------------------
# Bloc transformer pre-norm : x + attn(ln1(x)), puis x + ffn(ln2(x))
# ---------------------------------------------------------------------------
class Block:
    def __init__(self, d):
        self.ln1 = LayerNorm(d)
        self.attn = CausalSelfAttention(d)
        self.ln2 = LayerNorm(d)
        self.ffn = FeedForward(d)

    def forward(self, x):
        x = x + self.attn.forward(self.ln1.forward(x))
        x = x + self.ffn.forward(self.ln2.forward(x))
        return x

    def backward(self, dout):
        # Résiduelle : le gradient passe tel quel + à travers la branche
        dout = dout + self.ln2.backward(self.ffn.backward(dout))
        dout = dout + self.ln1.backward(self.attn.backward(dout))
        return dout

    def step(self, lr):
        for m in (self.ln1, self.attn, self.ln2, self.ffn):
            m.step(lr)


# ---------------------------------------------------------------------------
# Mini modèle de langage complet en NumPy
# ---------------------------------------------------------------------------
class NumpyLM:
    def __init__(self, vocab_size, d=32, block_size=32):
        self.block_size = block_size
        self.emb = rng.normal(0, 0.02, (vocab_size, d))       # embeddings tokens
        self.pos = rng.normal(0, 0.02, (block_size, d))       # positions apprises
        self.d_emb = np.zeros_like(self.emb)
        self.d_pos = np.zeros_like(self.pos)
        self.block = Block(d)
        self.ln_f = LayerNorm(d)
        self.head = Linear(d, vocab_size)

    def forward(self, idx):
        self.idx = idx                                   # (B, T)
        T = idx.shape[1]
        x = self.emb[idx] + self.pos[:T]                 # (B, T, d)
        x = self.block.forward(x)
        x = self.ln_f.forward(x)
        return self.head.forward(x)                      # logits (B, T, V)

    def loss_and_backward(self, logits, targets):
        """Cross-entropy + backprop complète jusqu'aux embeddings."""
        B, T, V = logits.shape
        probs = softmax(logits, axis=-1)

        # Loss : -log p(cible)
        flat = probs.reshape(-1, V)
        tflat = targets.reshape(-1)
        loss = -np.log(flat[np.arange(B * T), tflat] + 1e-12).mean()

        # Gradient de la cross-entropy + softmax combinés : (p - one_hot) / N
        dlogits = probs.copy()
        dlogits.reshape(-1, V)[np.arange(B * T), tflat] -= 1.0
        dlogits /= B * T

        # Backprop à travers tout le réseau
        dx = self.head.backward(dlogits)
        dx = self.ln_f.backward(dx)
        dx = self.block.backward(dx)

        # Gradient des embeddings : accumuler par indice (scatter-add)
        self.d_emb.fill(0.0)
        np.add.at(self.d_emb, self.idx, dx)
        self.d_pos = dx.sum(axis=0)[: self.pos.shape[0]]

        return loss

    def step(self, lr):
        self.emb -= lr * self.d_emb
        self.pos[: self.d_pos.shape[0]] -= lr * self.d_pos
        self.block.step(lr)
        self.ln_f.step(lr)
        self.head.step(lr)

    def generate(self, idx, n_tokens, temperature=0.8):
        for _ in range(n_tokens):
            logits = self.forward(idx[:, -self.block_size:])
            probs = softmax(logits[:, -1] / temperature, axis=-1)
            next_id = rng.choice(probs.shape[-1], p=probs[0])
            idx = np.concatenate([idx, [[next_id]]], axis=1)
        return idx


# ---------------------------------------------------------------------------
# Entraînement de démonstration
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from pathlib import Path

    text = Path("corpus.txt").read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)

    block_size, batch_size, lr = 32, 16, 0.5
    model = NumpyLM(vocab_size=len(chars), d=32, block_size=block_size)
    print(f"Vocab : {len(chars)} | corpus : {len(data)} tokens | NumPy pur, zéro autograd")

    for step in range(1001):
        ix = rng.integers(0, len(data) - block_size - 1, batch_size)
        x = np.stack([data[i : i + block_size] for i in ix])
        y = np.stack([data[i + 1 : i + block_size + 1] for i in ix])

        logits = model.forward(x)
        loss = model.loss_and_backward(logits, y)
        model.step(lr)

        if step % 100 == 0:
            print(f"step {step:4d} | loss {loss:.4f}")

    # Génération
    seed = np.array([[stoi["P"]]])
    out = model.generate(seed, 200)
    print("\n--- Génération ---")
    print("".join(itos[i] for i in out[0]))
