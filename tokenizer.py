"""
XoolFormer — Tokenizer niveau caractère.

"xool" = regarder/observer en wolof.

Le tokenizer le plus simple possible : chaque caractère unique du corpus
devient un token. Vocabulaire minuscule, aucune dépendance, parfait pour
comprendre le pipeline avant de passer à du BPE.
"""


class CharTokenizer:
    """Tokenizer caractère : texte <-> liste d'entiers."""

    def __init__(self, text: str):
        # Vocabulaire = tous les caractères uniques, triés pour être déterministe
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}  # string -> int
        self.itos = {i: ch for i, ch in enumerate(chars)}  # int -> string

    def encode(self, text: str) -> list[int]:
        """'Ndar' -> [23, 41, 38, 55] (exemple)"""
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        """[23, 41, 38, 55] -> 'Ndar'"""
        return "".join(self.itos[i] for i in ids)


if __name__ == "__main__":
    demo = "Xool bu baax ! Bienvenue sur NdarMarket."
    tok = CharTokenizer(demo)
    ids = tok.encode("Ndar")
    print(f"Vocab size : {tok.vocab_size}")
    print(f"'Ndar' -> {ids}")
    print(f"{ids} -> '{tok.decode(ids)}'")
