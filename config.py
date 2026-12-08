import torch

# ---- Model settings ----
n_embd = 64
n_head = 4
n_layer = 4
block_size = 64
dropout = 0.1

# ---- Training settings ----
batch_size = 32
max_iters = 3000
eval_interval = 500
eval_iters = 100
learning_rate = 1e-3
seed = 1337

# ---- Files ----
data_path = "input.txt"
model_path = "model.pt"

# ---- Device ----
device = "cuda" if torch.cuda.is_available() else "cpu"