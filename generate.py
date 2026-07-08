"""
XoolFormer — Génération de texte.

Charge le modèle entraîné et génère : greedy d'abord, puis sampling
avec temperature et top-k.

Usage :
    python generate.py --prompt "Produit : " --tokens 300
    python generate.py --prompt "Produit : " --mode sample --temperature 0.8 --top-k 20
"""

import argparse

import torch

from model import XoolFormer
from tokenizer import CharTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="xoolformer.pt")
    parser.add_argument("--prompt", default="Produit : ")
    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--mode", choices=["greedy", "sample"], default="sample")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Charger le checkpoint ----------------------------------------------
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    tokenizer = CharTokenizer(ckpt["text"])
    model = XoolFormer(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])

    # --- Encoder le prompt ---------------------------------------------------
    # Les caractères hors vocabulaire sont ignorés
    prompt_ids = [tokenizer.stoi[c] for c in args.prompt if c in tokenizer.stoi]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # --- Générer -------------------------------------------------------------
    if args.mode == "greedy":
        # Déterministe : toujours le token le plus probable.
        # Fiable mais répétitif — boucle souvent sur les mêmes phrases.
        out = model.generate_greedy(idx, max_new_tokens=args.tokens)
    else:
        # Sampling : tirage aléatoire pondéré par les probabilités.
        # temperature < 1 : plus conservateur / temperature > 1 : plus créatif
        # top_k : coupe la longue traîne des tokens improbables
        out = model.generate(
            idx,
            max_new_tokens=args.tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )

    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
