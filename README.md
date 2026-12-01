# OriginLM – A Decoder-Only Transformer Built from Scratch

A GPT-style autoregressive language model implemented and trained from scratch using **PyTorch**. This project explores the fundamental architecture and training techniques behind modern Large Language Models (LLMs), including Transformer blocks, causal self-attention, Byte Pair Encoding (BPE), mixed-precision training and autoregressive text generation.

The model is trained on a custom text corpus without relying on pretrained model weights.

---

## Project Overview

The objective of this project is to understand and implement the core components of a GPT-style language model, starting from tokenization and data preprocessing to model training and text generation.

The project features a custom decoder-only Transformer architecture with multiple Transformer blocks, multi-head causal self-attention, feed-forward networks, residual connections and layer normalization.

A Byte Pair Encoding tokenizer is used to convert raw text into token IDs, allowing the model to learn and generate text at the subword level.

The training pipeline also incorporates memory and computational optimizations to make training feasible on consumer-grade GPU hardware.

## Architecture

The model follows the decoder-only Transformer architecture introduced in the GPT family of language models.

### Core Components

- **Token Embeddings:** Converts token IDs into dense vector representations.
- **Positional Embeddings:** Provides positional information to token representations.
- **Multi-Head Causal Self-Attention:** Allows tokens to attend to previous tokens while preventing access to future tokens.
- **Feed-Forward Networks:** Processes learned representations through nonlinear transformations.
- **Residual Connections:** Helps maintain information flow throughout the network.
- **Layer Normalization:** Stabilizes training and improves optimization.
- **Language Modeling Head:** Projects hidden representations into vocabulary-sized logits for next-token prediction.

### Model Configuration

| Hyperparameter | Value |
|---|---:|
| Total Parameters | 10.11 Million |
| Vocabulary Size | 1,000 |
| Embedding Dimension | 256 |
| Transformer Layers | 8 |
| Attention Heads | 8 |
| Head Dimension | 32 |
| Feed-Forward Dimension | 1,024 |
| Context Length | 512 |
| Dropout | 0.1 |
| Weight Decay | 0.05 |

---

## Tokenization

The project uses **Byte Pair Encoding (BPE)** for subword tokenization through the Hugging Face Tokenizers library.

Unlike character-level tokenization, BPE learns frequently occurring character sequences and represents them as individual tokens.

This provides a more compact representation of text and allows the model to learn meaningful subword patterns.

Key details:

- BPE-based tokenizer.
- Vocabulary size of 1,000 tokens.
- Tokenization using the Hugging Face Tokenizers library.
- Consistent tokenizer usage during training and inference.

## Data Processing Pipeline

The training pipeline includes several preprocessing stages:

1. Loading the raw text corpus.
2. Cleaning and preprocessing the dataset.
3. Tokenizing the text using the trained BPE tokenizer.
4. Converting text into numerical token IDs.
5. Splitting the tokenized data into training and validation sets.

The current dataset contains approximately 521 MB of raw text, which was reduced to approximately 173.7 MB after preprocessing.

The dataset is divided using a 90:10 training-validation split.

## Training Pipeline

The model is trained using next-token prediction with Cross-Entropy Loss.

Given a sequence of tokens, the model learns to predict the next token based on the preceding context.

### Optimization Techniques

Several techniques were incorporated to improve training efficiency and GPU memory utilization:

- **AdamW Optimizer:** Used for parameter optimization with weight decay.
- **Learning Rate Scheduling:** Gradually adjusts the learning rate during training.
- **Automatic Mixed Precision (AMP):** Uses FP16 computations where appropriate to improve computational efficiency.
- **Gradient Scaling:** Helps maintain numerical stability during FP16 training.
- **Gradient Accumulation:** Accumulates gradients across multiple smaller batches to achieve a larger effective batch size.
- **Dropout:** Helps reduce overfitting.
- **Gradient Clipping:** Restricts excessively large gradients during optimization.

### Training Configuration

| Parameter | Value |
|---|---:|
| Optimizer | AdamW |
| Initial Learning Rate | 0.0003 |
| Minimum Learning Rate | 0.00003 |
| Warmup Steps | 200 |
| Training Iterations | 10,000 |
| Micro Batch Size | 8 |
| Gradient Accumulation Steps | 4 |
| Effective Batch Size | 32 |
| Weight Decay | 0.05 |
| Dropout | 0.1 |
| Training Precision | FP16 AMP |
| Data Split | 90:10 |

---

## Training Results

The latest training experiment achieved the following results:

| Metric | Result |
|---|---:|
| Model Parameters | 10.11 Million |
| Training Iterations | 10,000 |
| Final Training Loss | 1.2863 |
| Final Validation Loss | **1.2839** |
| Training Duration | Approximately 2 hours 59 minutes |

The close relationship between training and validation loss indicates that the model generalizes reasonably well on the held-out validation dataset.

### Training Observations

During training, the model progressively learned statistical patterns, sentence structures, punctuation, numerical expressions and relationships between frequently occurring tokens.

The generated samples demonstrate recognizable language patterns, although semantic coherence and long-range contextual consistency remain areas for improvement.

---

## Text Generation

The model supports autoregressive text generation.

Starting from an initial prompt, it repeatedly predicts the next token and appends it to the existing sequence.

The generation process supports temperature-based sampling to control the randomness and diversity of generated text.

Example generation settings:

```python
temperature = 0.8
```

The model can generate text based on learned patterns from its training corpus.

See the generated samples in the repository's screenshots and examples.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| PyTorch | Deep Learning framework |
| Hugging Face Tokenizers | BPE tokenization |
| NumPy | Numerical operations and data processing |
| tqdm | Training and preprocessing progress bars |
| CUDA | GPU acceleration |

---

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/parassoni04/Shakespeare-GPT.git

cd Shakespeare-GPT
```

### 2. Install dependencies

```bash
pip install torch tokenizers numpy tqdm
```

Install a CUDA-enabled PyTorch build compatible with your GPU and CUDA environment.

### 3. Prepare the dataset

Place your training corpus in the appropriate input directory and configure the dataset path in the training script.

Ensure that the tokenizer vocabulary and model vocabulary configurations match.

### 4. Train the model

```bash
python train.py
```

### 5. Generate text

```bash
python generate.py
```

Refer to the configuration and script files for additional settings.

---

> **Project History:** This project was originally developed as *Shakespeare-GPT*, a character-level language model trained on Shakespeare's works. It has since evolved into a more general GPT-style language model, incorporating BPE tokenization, a larger training corpus and an improved Transformer architecture.

## Current Limitations

Although the model successfully learns recognizable language patterns, it has several limitations:

- Limited model capacity compared with modern LLMs.
- Restricted vocabulary size.
- Limited context window.
- Inconsistent semantic coherence in longer generations.
- Occasional repetition and loss of contextual consistency.

These limitations provide opportunities for further experimentation and improvement.

## Future Improvements

- Experiment with larger BPE vocabularies.
- Explore larger and more diverse training datasets.
- Investigate architectural improvements.
- Experiment with different context lengths and embedding dimensions.
- Improve generation quality and sampling strategies.
- Explore model quantization and inference optimization.
- Implement more comprehensive evaluation metrics.

---

## Acknowledgements

This project was developed as a hands-on exploration of Transformer architectures and modern language modeling techniques.

The implementation was inspired by the original Transformer architecture and the GPT family of autoregressive language models.

**Built with PyTorch, curiosity and a lot of experimentation.**
