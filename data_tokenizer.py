with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()
print("Total characters:", len(text))
print("First 200 characters:")
print(text[:200])
chars = sorted(list(set(text)))
vocab_size = len(chars)
print("Unique characters:", vocab_size)
print("Vocabulary:", "".join(chars))

#charcater to integer mapping 
stoi = {ch: i for i, ch in enumerate(chars)}#string to integer
itos = {i: ch for i, ch in enumerate(chars)}#integer to string
def encode(s):
    return [stoi[c] for c in s]
def decode(ids):
    return "".join([itos[i] for i in ids])
sample = "hii there"
encoded = encode(sample)
print("Encoded:", encoded)
print("Decoded:", decode(encoded))