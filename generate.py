import torch

import config
from model import GPT
from tokenizer import get_tokenizer

device = config.device
torch.manual_seed(42)

tok = get_tokenizer()

checkpoint = torch.load(config.model_path, map_location=device)

if "model_state" in checkpoint:
    # New format: weights + config saved together
    cfg = checkpoint["config"]
    state = checkpoint["model_state"]
else:
    # Old format: only weights, so use values from config.py
    cfg = {
        "vocab_size": tok.vocab_size,
        "n_embd": config.n_embd,
        "n_head": config.n_head,
        "n_layer": config.n_layer,
        "block_size": config.block_size,
        "dropout": config.dropout,
    }
    state = checkpoint

model = GPT(
    cfg["vocab_size"],
    cfg["n_embd"],
    cfg["n_head"],
    cfg["n_layer"],
    cfg["block_size"],
    cfg["dropout"],
).to(device)
model.load_state_dict(state)
model.eval()

context = torch.tensor([tok.encode("ROMEO:")], dtype=torch.long, device=device)
output = model.generate(context, max_new_tokens=500, temperature=0.8)

print(tok.decode(output[0].tolist()))