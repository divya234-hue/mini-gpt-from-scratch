import torch
from model import GPT

n_embd = 64
n_head = 4
n_layer = 4
block_size = 64
dropout = 0.1

device = "cuda" if torch.cuda.is_available() else "cpu"

with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}


def encode(s):
    return [stoi[c] for c in s]


def decode(ids):
    return "".join([itos[i] for i in ids])


model = GPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)
model.load_state_dict(torch.load("model.pt", map_location=device))
model.eval()

settings = [
    ("Only temperature 1.0 (no filter)", dict(temperature=1.0)),
    ("Top-k = 10", dict(temperature=1.0, top_k=10)),
    ("Top-p = 0.9", dict(temperature=1.0, top_p=0.9)),
    ("Temp 0.8 + Top-k 20 + Top-p 0.9", dict(temperature=0.8, top_k=20, top_p=0.9)),
]

for name, kwargs in settings:
    torch.manual_seed(42)
    context = torch.tensor([encode("ROMEO:")], dtype=torch.long, device=device)
    output = model.generate(context, max_new_tokens=250, **kwargs)
    print("=" * 50)
    print(name)
    print("=" * 50)
    print(decode(output[0].tolist()))
    print()