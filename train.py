import torch
import torch.nn.functional as F
import math
from tokenizers import Tokenizer
from tqdm import tqdm

import model
from model import GPTLanguageModel
from config import *
# from bpe_tokenizer import encode, decode

device = "cuda" if torch.cuda.is_available() else "cpu"

# with open('input/input.txt', 'r', encoding = 'utf-8') as f:
with open('input/claude_utf8.txt', 'r', encoding = 'utf-8') as f:
# with open('input/ri_data.txt', 'r', encoding = 'utf-8') as f:
    text = f.read()

print("File Opened Successfully")
print('Size of data : ', len(text)/1e6,'M')
n = int(len(text)/3)
text = text[:n]
print('Dataset Shinked')
print(f"Size of Data : {len(text)/1e6} M")

# build_tokenizer(text)
tokenizer = Tokenizer.from_file("Tokenizer/bpetokenizer.json")

vocab_size = tokenizer.get_vocab_size()

print("Tokenizer Loaded")
print("Vocabulary Size : ", tokenizer.get_vocab_size())

def encode(text):
    return tokenizer.encode(text).ids

def decode(token_ids):
    return tokenizer.decode(token_ids)

# ===================================Dataset Preparation===================================

# Train-validation split
# data = torch.tensor(encode(text), dtype = torch.long)

print("Tokenization Started...")

chunk_size = 1000000
tokens = []

chunks = range(0, len(text), chunk_size)

for i in tqdm(chunks, desc="Tokenizing Dataset", unit="chunk"):
    chunk = text[i:i + chunk_size]

    encoded = tokenizer.encode(chunk).ids
    tokens.extend(encoded)

tokens = torch.tensor(tokens)

print("Tokenization Completed")

print("Splitting Data...")
split_index = int(split_ratio*len(tokens))
train_data = tokens[:split_index]
val_data = tokens[split_index:]

# Creating Batches
def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size - 1, (batch_size, ))
    x = torch.stack([data[i : i+block_size] for i in ix])
    y = torch.stack([data[i+1 : i+block_size+1] for i in ix])
    # print("Maximum token ID:", data.max().item())
    # print("Minimum token ID:", data.min().item())
    x = x.to(device)
    y = y.to(device)
    return x,y # Dimension : (batch_size, block_size) 

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, targets = get_batch(split)
            with torch.no_grad():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits, loss = model(x, targets)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

def lr_lambda(step):

    if step < warmup_steps:
        return (step + 1) / warmup_steps

    progress = (step - warmup_steps) / (epochs - warmup_steps)

    return min_lr / learning_rate + (
        1 - min_lr / learning_rate
    ) * 0.5 * (1 + math.cos(math.pi * progress))


# ====================================Training-Loop========================================

print("Loading Model...")
model = GPTLanguageModel(vocab_size, embedding, block_size, n_layers, n_heads, p_dropout).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr = learning_rate, weight_decay = weight_decay)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda)

# Scaler
scaler = torch.amp.GradScaler("cuda")

print("Number of Parameters =",(sum(p.numel() for p in model.parameters()))/1000000, "M")
print("Model parameter dtype : ", next(model.parameters()).dtype)
print("Training Started...")

for i in tqdm(range(epochs + 1), desc = "Training Progress : ", unit = "iterations"):

    if i % 500 == 0:
            losses = estimate_loss()
            tqdm.write(f"For {i:4d}th iteration, Learning Rate : {optimizer.param_groups[0]['lr']:.2e}, Training Loss : {losses['train']:.4f}, Validation Loss : {losses['val']:.4f}")

            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'step': i,
                'config': {
                    'vocab_size': vocab_size,
                    'embedding': embedding,
                    'block_size': block_size,
                    'n_layers': n_layers,
                    'n_heads': n_heads
                }
            }, f'saved_parameters/checkpoint{i}.pth')


    # Getting training batch
    optimizer.zero_grad(set_to_none=True)

    for micro_step in range(micro_steps):
        x, targets = get_batch('train')


        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits, loss = model(x, targets)

        # Scaled Backpropagation
        scaler.scale(loss).backward()
    # Micro step should end here

    # Unscaling gradients
    scaler.unscale_(optimizer)

    # Graditent clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    # Update parameters
    scaler.step(optimizer)
    scaler.update()

    # Update Learning Rate
    scheduler.step()

print("Training Completed")
# print(f"Final Training Loss : {losses['train']:.4f}")
# print(f"Final Validation Loss : {losses['val']:.4f}")

torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'config': {
                'vocab_size': vocab_size,
                'embedding': embedding,
                'block_size': block_size,
                'n_layers': n_layers,
                'n_heads': n_heads
            }
            }, 'saved_parameters/checkpoint_final.pth')