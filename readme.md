# Mini-GPT: A Character-Level GPT Trained From Scratch

Repository: https://github.com/divya234-hue/mini-gpt-from-scratch

A small GPT (decoder-only Transformer) built and trained from scratch in PyTorch on the Tiny Shakespeare dataset. No pretrained weights, no high-level libraries: tokenizer, self-attention, transformer blocks, training loop and text generation are all written by hand.

## Highlights

- Character-level tokenizer (65-character vocabulary) as a reusable `CharTokenizer` class
- Causal multi-head self-attention (4 heads)
- 4 Transformer blocks with residual connections, LayerNorm and dropout
- AdamW training with train/validation evaluation
- Autoregressive text generation with temperature, top-k and top-p (nucleus) sampling
- Single `config.py` for all settings, and checkpoints that store weights together with the model config
- Trains in about 5 minutes on a CPU (no GPU needed)

## Model Configuration

All settings live in `config.py`.

| Setting | Value |
|---|---|
| Parameters | 211,777 |
| Embedding size (`n_embd`) | 64 |
| Attention heads (`n_head`) | 4 |
| Layers (`n_layer`) | 4 |
| Context length (`block_size`) | 64 |
| Batch size | 32 |
| Dropout | 0.1 |
| Optimizer | AdamW (lr = 1e-3) |
| Training steps | 3000 |

## Results

Training on CPU took about 294 seconds.

| Step | Train loss | Val loss |
|---|---|---|
| 0 | 4.3399 | 4.3492 |
| 500 | 2.2512 | 2.2647 |
| 1000 | 2.0195 | 2.0575 |
| 1500 | 1.8674 | 1.9523 |
| 2000 | 1.7742 | 1.8853 |
| 2500 | 1.7290 | 1.8544 |
| 3000 | 1.6739 | 1.8206 |

The starting loss (about 4.3) is close to random guessing over 65 characters (ln 65 = 4.17). The loss falls steadily, which shows the model is learning.

## Sample Output

Prompt: `ROMEO:` (temperature 0.8)

```
ROMEO:
As look shall, you more hear and on the bend.

CAMILLLO:
My go laid the dreath the mair to graces,

DUKE VINCENTIO:
Away
Home, me to hing the hold, a whought how not brown not hear,
```

The model learns the play format (speaker names, colons, line breaks) and many real English words. Many words are still made up because the model is tiny, character-level and trained for only a few minutes.

## Sampling Experiments

Generation is autoregressive: predict the next character, sample from the probabilities, append it, and repeat. Three controls shape the sampling:

- **Temperature:** divides the logits. Low values give safe, repetitive text. High values give diverse but noisier text.
- **Top-k:** keeps only the `k` most probable characters and sets the rest to zero probability.
- **Top-p (nucleus):** keeps the smallest set of characters whose total probability reaches `p`. It adapts to how confident the model is.

### Effect of temperature

| Temperature | Behaviour |
|---|---|
| 0.3 | Safe but repetitive ("the heart the come the...") |
| 0.8 | Balanced, best quality |
| 1.5 | Very random, more gibberish |

### Effect of top-k and top-p (same seed, 250 characters)

| Setting | Observation |
|---|---|
| Temperature 1.0, no filter | Most noise: invented speaker names and stray characters |
| Top-k = 10 | Fewer odd characters and cleaner speaker names |
| Top-p = 0.9 | Cleanest punctuation and line structure |
| Temp 0.8 + top-k 20 + top-p 0.9 | Safest, but more repetitive |

More filtering gives cleaner but less varied text. Sampling can remove unlikely characters, but it cannot make a small model smarter: invented words remain because the model itself is tiny and character-level.

## Project Structure

```
mini-gpt-from-scratch/
├── config.py              # All hyperparameters and file paths
├── tokenizer.py           # CharTokenizer class (encode / decode)
├── model.py               # GPT model (Head, MultiHeadAttention, Block, GPT)
├── train.py               # Training loop, saves model.pt (weights + config)
├── generate.py            # Generates text from the trained model
├── temperature_test.py    # Compares temperatures 0.3, 0.8 and 1.5
├── sampling_test.py       # Compares top-k and top-p sampling
├── check_setup.py         # Verifies PyTorch installation
├── data_tokenizer.py      # Early tokenizer demo (learning step)
├── data_batches.py        # Early batching demo (learning step)
├── attention_demo.py      # Self-attention demo with causal mask
├── input.txt              # Tiny Shakespeare dataset
├── model.pt               # Trained checkpoint (about 1 MB)
├── requirements.txt
└── README.md
```

## Setup (Windows, PowerShell)

```powershell
git clone https://github.com/divya234-hue/mini-gpt-from-scratch.git
cd mini-gpt-from-scratch
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activation script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

If `input.txt` is missing, download it:

```powershell
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt" -OutFile "input.txt"
```

## Usage

Generate text with the included trained model:

```powershell
python generate.py
```

Compare temperatures:

```powershell
python temperature_test.py
```

Compare top-k and top-p sampling:

```powershell
python sampling_test.py
```

Use the sampling options in your own code:

```python
output = model.generate(context, max_new_tokens=300, temperature=0.8, top_k=20, top_p=0.9)
```

Train from scratch (about 5 minutes on CPU, overwrites `model.pt`):

```powershell
python train.py
```

To train a different size, edit the values in `config.py` and run `train.py` again. The checkpoint stores the model config, so `generate.py` rebuilds the correct model size automatically.

## How It Works

1. **Tokenizer:** each unique character is mapped to an integer by `CharTokenizer`.
2. **Batches:** random chunks of 64 characters are the input `x`, and the same chunk shifted by one character is the target `y`.
3. **Model:** token and position embeddings go through 4 Transformer blocks, then a linear layer gives scores for the next character.
4. **Causal mask:** each position can only attend to earlier positions, so the model cannot see the future.
5. **Training:** cross-entropy loss between predicted and actual next character, optimized with AdamW.
6. **Checkpoint:** `model.pt` stores the weights and the model config together.
7. **Generation:** predict the next character, filter with top-k / top-p, sample, append it, and repeat.

## Limitations

- Character-level modeling, so words are often misspelled or invented.
- Very small model and very short training.
- Trained only on Shakespeare, so it only imitates that style.

## Future Improvements

- Larger model (more layers, bigger embeddings, longer context)
- Subword tokenization (BPE)
- Learning rate scheduling and gradient clipping
- Loss curve plot
- GPU training

## Acknowledgements

- Dataset: Tiny Shakespeare, from Andrej Karpathy's `char-rnn` repository.
- The architecture follows the standard GPT design, inspired by Andrej Karpathy's "Let's build GPT" tutorial.