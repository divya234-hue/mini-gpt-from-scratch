from config import data_path


class CharTokenizer:
    def __init__(self, text):
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join([self.itos[i] for i in ids])


def load_text(path=data_path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def get_tokenizer():
    return CharTokenizer(load_text())


if __name__ == "__main__":
    tok = get_tokenizer()
    print("Vocab size:", tok.vocab_size)

    sample = "hii there"
    encoded = tok.encode(sample)
    print("Encoded:", encoded)
    print("Decoded:", tok.decode(encoded))