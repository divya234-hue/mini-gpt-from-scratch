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

for temp in [0.3, 0.8, 1.5]:
    torch.manual_seed(42)
    context = torch.tensor([encode("ROMEO:")], dtype=torch.long, device=device)
    output = model.generate(context, max_new_tokens=250, temperature=temp)
    print("=" * 50)
    print(f"TEMPERATURE = {temp}")
    print("=" * 50)
    print(decode(output[0].tolist()))
    print()