import torch
import torch.nn.functional as F
torch.manual_seed(1337)
B, T, C = 4, 8, 32
x = torch.randn(B, T, C)
print("x shape:", x.shape)

# ---- Part 1: simple average of past tokens ----
tril = torch.tril(torch.ones(T, T))
wei = tril / tril.sum(dim=1, keepdim=True)
out_avg = wei @ x
print("Average weights (row 3):", wei[3])
print("out_avg shape:", out_avg.shape)

# ---- Part 2: single head of self-attention ----
head_size = 16
key = torch.nn.Linear(C, head_size, bias=False)
query = torch.nn.Linear(C, head_size, bias=False)
value = torch.nn.Linear(C, head_size, bias=False)
k = key(x)
q = query(x)
v = value(x)
wei = q @ k.transpose(-2, -1) * head_size ** -0.5
mask = torch.tril(torch.ones(T, T))
wei = wei.masked_fill(mask == 0, float("-inf"))
wei = F.softmax(wei, dim=-1)
out = wei @ v
print("wei shape:", wei.shape)
print("First sequence attention weights:")
print(wei[0])
print("Row sums:", wei[0].sum(dim=-1))
print("out shape:", out.shape)