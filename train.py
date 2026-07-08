"""
XoolFormer — Boucle d'entraînement.

Cross-entropy + AdamW, sur un corpus texte (fiches produits NdarMarket).

Usage :
    python train.py                # entraîne et sauvegarde xoolformer.pt
    python train.py --steps 5000   # plus long
"""

import argparse
import time
from pathlib import Path

import torch

from model import XoolConfig, XoolFormer
from tokenizer import CharTokenizer


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    """
    Tire batch_size fenêtres aléatoires du corpus.
    x = tokens[i : i+T], y = tokens[i+1 : i+T+1] (décalé de 1 : prédire le suivant)
    """
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, device, iters=20):
    model.eval()
    out = {}
    for name, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(iters)
        for i in range(iters):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="corpus.txt")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=200)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1337)

    # --- Données -----------------------------------------------------------
    text = Path(args.corpus).read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    n = int(0.9 * len(data))  # 90 % train / 10 % validation
    train_data, val_data = data[:n], data[n:]
    print(f"Corpus : {len(data)} tokens, vocab : {tokenizer.vocab_size} caractères")

    # --- Modèle ------------------------------------------------------------
    config = XoolConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
    )
    model = XoolFormer(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"XoolFormer : {n_params / 1e3:.1f}k paramètres, device = {device}")

    # --- Optimiseur : AdamW (Adam + weight decay découplé) ------------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # --- Boucle d'entraînement ----------------------------------------------
    t0 = time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0:
            losses = estimate_loss(
                model, train_data, val_data, args.block_size, args.batch_size, device
            )
            print(
                f"step {step:5d} | train {losses['train']:.4f} "
                f"| val {losses['val']:.4f} | {time.time() - t0:.0f}s"
            )

        x, y = get_batch(train_data, args.block_size, args.batch_size, device)
        _, loss = model(x, y)          # forward -> logits + cross-entropy

        optimizer.zero_grad(set_to_none=True)
        loss.backward()                 # backward : autograd calcule les gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # stabilité
        optimizer.step()                # mise à jour des poids

    # --- Sauvegarde ---------------------------------------------------------
    torch.save(
        {"model": model.state_dict(), "config": config, "text": text},
        "xoolformer.pt",
    )
    print("Modèle sauvegardé -> xoolformer.pt")


if __name__ == "__main__":
    main()
