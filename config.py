import torch

# General Hyperparameters
batch_size = 16
micro_steps = 4
embedding = 256
block_size = 512
vocab_size = 1000

# Model Architecture
n_heads = 8
n_layers = 12
head_size = embedding // n_heads
hidden_dim = embedding * 4

# Training Variables
learning_rate = 0.0003
min_lr = 0.00003
epochs = 10000
warmup_steps = 200
eval_iters = 100

# Regularization
weight_decay = 0.05
p_dropout = 0.1

# Output Variables
temperature = 0.8

split_ratio = 0.9

device = "cuda" if torch.cuda.is_available() else "cpu"