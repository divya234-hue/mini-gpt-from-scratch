import time
import torch

import config
from model import GPT
from tokenizer import get_tokenizer, load_text

device = config.device
print("Using device:", device)

torch.manual_seed(config.seed)

# ---- Data + tokenizer ----
tok = get_tokenizer()
vocab_size = tok.vocab_size

data = torch.tensor(tok.encode(load_text()), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - config.block_size, (config.batch_size,))
    x = torch.stack([d[i : i + config.block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + config.block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# ---- Model + optimizer ----
model = GPT(
    vocab_size,
    config.n_embd,
    config.n_head,
    config.n_layer,
    config.block_size,
    config.dropout,
).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
print("Parameters:", sum(p.numel() for p in model.parameters()))

# ---- Training loop ----
start = time.time()
for it in range(config.max_iters + 1):
    if it % config.eval_interval == 0:
        losses = estimate_loss()
        elapsed = time.time() - start
        print(
            f"step {it}: train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}, time {elapsed:.0f}s"
        )

    if it == config.max_iters:
        break

    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# ---- Save weights + config together ----
checkpoint = {
    "model_state": model.state_dict(),
    "config": {
        "vocab_size": vocab_size,
        "n_embd": config.n_embd,
        "n_head": config.n_head,
        "n_layer": config.n_layer,
        "block_size": config.block_size,
        "dropout": config.dropout,
    },
}
torch.save(checkpoint, config.model_path)
print("Model saved to", config.model_path)