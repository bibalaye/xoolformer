# 🧠 XoolFormer

> **« Xool »** signifie *regarder / observer* en wolof.
> XoolFormer est un mini-LLM Transformer decoder-only codé entièrement à la main, entraîné sur des fiches produits de **NdarMarket** — un marché en ligne fictif de Saint-Louis du Sénégal.

---

## 🎯 Objectif

Ce projet est **100 % pédagogique**. Il implémente de zéro, brique par brique, un modèle de langage de type GPT-2 pour comprendre :

- Comment fonctionne l'**attention causale multi-têtes**
- Comment s'empilent les **blocs Transformer** (pre-norm, résiduel)
- Comment un modèle **apprend à générer du texte** token par token
- Comment fonctionnent le **forward pass** et le **backward pass** (version NumPy sans autograd)

Aucun raccourci : pas de `nn.Transformer`, pas de `nn.MultiheadAttention`, tout est construit avec des `nn.Linear`, `nn.LayerNorm` et `nn.Embedding`.

---

## 🏗️ Architecture

```
tokens → Embedding + PositionalEncoding (sinusoïdal)
       → 4 × [ LayerNorm → MultiHeadAttention (masque causal) → +résiduel
                LayerNorm → FeedForward (expansion ×4, GELU)  → +résiduel ]
       → LayerNorm final
       → Projection vocabulaire (weight tying avec l'embedding)
```

### Hyperparamètres par défaut

| Paramètre        | Valeur |
|-------------------|--------|
| `n_layer`         | 4      |
| `n_head`          | 4      |
| `n_embd` (d_model)| 128   |
| `block_size`      | 128    |
| `dropout`         | 0.1    |
| Tokenizer         | Caractère (char-level) |
| Taille du modèle  | ~100k paramètres |

---

## 📁 Structure du projet

```
xoolformer/
├── model.py               # Architecture Transformer complète (PyTorch)
├── tokenizer.py           # Tokenizer niveau caractère
├── train.py               # Boucle d'entraînement (AdamW + cross-entropy)
├── generate.py            # Génération de texte (greedy / sampling)
├── numpy_transformer.py   # 🎁 BONUS : Transformer en NumPy pur (backprop à la main)
├── corpus.txt             # Corpus d'entraînement (fiches produits NdarMarket)
└── README.md
```

### Détail des fichiers

| Fichier | Description |
|---------|-------------|
| `model.py` | Définit `XoolConfig`, `MultiHeadAttention`, `FeedForward`, `TransformerBlock`, `PositionalEncoding` et `XoolFormer`. Inclut les méthodes `generate()` (sampling) et `generate_greedy()` (argmax). |
| `tokenizer.py` | `CharTokenizer` — chaque caractère unique du corpus devient un token. Vocabulaire minuscule (~70 tokens), zéro dépendance. |
| `train.py` | Entraîne le modèle sur le corpus. Split 90/10 train/val, évalue la loss périodiquement, sauvegarde `xoolformer.pt`. |
| `generate.py` | Charge un checkpoint et génère du texte à partir d'un prompt. Supporte le mode greedy et le sampling avec `temperature` et `top_k`. |
| `numpy_transformer.py` | Réimplémente un mini-transformer **sans autograd** : chaque couche code `forward()` ET `backward()`. La meilleure façon de comprendre ce que PyTorch fait pour vous. |
| `corpus.txt` | 12 fiches produits sénégalais (thiéboudienne, café Touba, bissap, wax, etc.) — ~3 Ko. |

---

## ⚙️ Prérequis

- **Python** ≥ 3.10
- **PyTorch** ≥ 2.0 (pour `model.py`, `train.py`, `generate.py`)
- **NumPy** (pour `numpy_transformer.py`)

```bash
pip install torch numpy
```

> 💡 Sur Google Colab, PyTorch et NumPy sont déjà installés — aucune installation nécessaire.

---

## 🚀 Utilisation en local

### 1. Entraîner le modèle

```bash
python train.py
```

Options disponibles :

```bash
python train.py --corpus corpus.txt \
                --steps 2000 \
                --batch-size 32 \
                --block-size 128 \
                --lr 3e-4 \
                --eval-every 200
```

Le modèle entraîné est sauvegardé dans `xoolformer.pt`.

### 2. Générer du texte

**Sampling** (créatif, avec contrôle de temperature) :

```bash
python generate.py --prompt "Produit : " --tokens 300 --mode sample --temperature 0.8 --top-k 20
```

**Greedy** (déterministe, toujours le token le plus probable) :

```bash
python generate.py --prompt "Produit : " --tokens 300 --mode greedy
```

### 3. Tester le tokenizer

```bash
python tokenizer.py
```

### 4. Lancer la version NumPy pure (bonus)

```bash
python numpy_transformer.py
```

---

## ☁️ Tester sur Google Colab

### Étape 1 — Uploader les fichiers

```python
from google.colab import files
uploaded = files.upload()
# Sélectionner : model.py, tokenizer.py, train.py, generate.py,
#                corpus.txt, numpy_transformer.py
```

### Étape 2 — Activer le GPU (optionnel)

> `Runtime → Change runtime type → T4 GPU`
>
> Le code détecte automatiquement CUDA. Le corpus est petit, donc le CPU suffit (~1 min pour 2000 steps).

### Étape 3 — Entraîner

```python
!python train.py --steps 2000
```

Pour un meilleur résultat :

```python
!python train.py --steps 5000
```

### Étape 4 — Générer

```python
!python generate.py --prompt "Produit : " --tokens 300 --mode sample --temperature 0.8 --top-k 20
```

### Étape 5 — Utilisation interactive dans le notebook

```python
import torch
from model import XoolFormer
from tokenizer import CharTokenizer

# Charger le modèle
ckpt = torch.load("xoolformer.pt", map_location="cpu", weights_only=False)
tokenizer = CharTokenizer(ckpt["text"])
model = XoolFormer(ckpt["config"])
model.load_state_dict(ckpt["model"])

# Générer
prompt = "Produit : "
ids = [tokenizer.stoi[c] for c in prompt if c in tokenizer.stoi]
idx = torch.tensor([ids], dtype=torch.long)

out = model.generate(idx, max_new_tokens=200, temperature=0.8, top_k=20)
print(tokenizer.decode(out[0].tolist()))
```

### Étape 6 — Version NumPy pure

```python
!python numpy_transformer.py
```

---

## 📖 Concepts implémentés

| Concept | Où dans le code |
|---------|-----------------|
| Scaled dot-product attention | `model.py` → `scaled_dot_product_attention()` |
| Masque causal (triangulaire inf.) | `model.py` → `MultiHeadAttention.__init__()` |
| Multi-head attention | `model.py` → `MultiHeadAttention` |
| Feed-forward (expansion ×4 + GELU) | `model.py` → `FeedForward` |
| Pre-norm (LayerNorm avant chaque sous-couche) | `model.py` → `TransformerBlock` |
| Connexions résiduelles | `model.py` → `TransformerBlock.forward()` |
| Positional encoding sinusoïdal | `model.py` → `PositionalEncoding` |
| Weight tying (embedding = tête de sortie) | `model.py` → `XoolFormer.__init__()` |
| Génération autorégressive (sampling + greedy) | `model.py` → `generate()`, `generate_greedy()` |
| Tokenization caractère | `tokenizer.py` → `CharTokenizer` |
| Backpropagation manuelle (sans autograd) | `numpy_transformer.py` |
| Dérivée de softmax, matmul, ReLU, LayerNorm | `numpy_transformer.py` |

---

## 🔧 Personnalisation

### Modifier le corpus

Remplacez le contenu de `corpus.txt` par votre propre texte. Le tokenizer s'adapte automatiquement (il construit le vocabulaire à partir des caractères présents).

### Changer la taille du modèle

Éditez les valeurs dans `train.py` ou passez-les en argument :

```python
config = XoolConfig(
    vocab_size=tokenizer.vocab_size,
    block_size=256,   # contexte plus long
    n_layer=6,        # plus de couches
    n_head=8,         # plus de têtes
    n_embd=256,       # dimension plus grande
)
```

### Passer à un tokenizer BPE

Le `CharTokenizer` est volontairement simple. Pour un vrai projet, remplacez-le par un tokenizer BPE (par ex. `tiktoken` ou `sentencepiece`).

---

## 📚 Références

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al. (2017)
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — GPT-2, Radford et al. (2019)
- [nanoGPT](https://github.com/karpathy/nanoGPT) — Andrej Karpathy

---

## 📄 Licence

Projet éducatif en accès libre. Utilisez, modifiez et partagez comme vous le souhaitez.

---

<p align="center">
  Fait avec ❤️ à Saint-Louis du Sénégal 🇸🇳
</p>
