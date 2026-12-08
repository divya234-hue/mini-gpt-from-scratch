import torch
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)} #string to integer
itos = {i: ch for i, ch in enumerate(chars)}#integer to string
def encode(s):
    return [stoi[c] for c in s]
def decode(ids):
    return "".join([itos[i] for i in ids])
data = torch.tensor(encode(text), dtype=torch.long)
print("Data shape:", data.shape)
print("Data dtype:", data.dtype)
n = int(0.9 * len(data)) # 90% cut-offpoint
train_data = data[:n]
val_data = data[n:]
print("Train size:", len(train_data))
print("Val size:", len(val_data))
block_size = 8
batch_size = 4
torch.manual_seed(1337)
def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x, y
xb, yb = get_batch("train")
print("x shape:", xb.shape)
print("y shape:", yb.shape)
print("x:")
print(xb)
print("y:")
print(yb)
print("---- Context -> Target examples (first sequence) ----")
for t in range(block_size):
    context = xb[0, : t + 1]
    target = yb[0, t]
    print(f"Context {context.tolist()} -> Target {target.item()}")