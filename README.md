# Decoder-Only Transformer Implementation

This repository contains a PyTorch implementation of a single-layer autoregressive decoder-only Transformer from scratch. The implementation includes custom-built Multi-Head Masked Self-Attention, a vocabulary builder, and a custom dataset loader for training on text stories.

## Features

- **From-Scratch Implementation**: Core components like `MultiHeadMaskedSelfAttention` and `Vocabulary` are built from the ground up without using `nn.MultiheadAttention`.
- **Pre-trained Word Embeddings**: Supports loading GloVe word vectors with dynamic adaptation to match the Transformer's `d_model` dimension.
- **Autoregressive Generation**: Uses Beam Search for high-quality text generation during inference.
- **Ablation Studies**: Built-in support for running ablation experiments (e.g., changing number of heads, trainable embeddings, context length, layer normalization, beam size).
- **Attention Visualisation**: Automatically generates and saves attention map plots (PNG) during training to visualize what the model is focusing on.

## Prerequisites

- Python 3.7+
- PyTorch
- NumPy
- Pandas
- Matplotlib

You can install the required packages using pip:

```bash
pip install torch numpy pandas matplotlib
```

## Dataset and GloVe Embeddings

1. **Dataset**: The model expects a CSV file containing stories. It looks for columns named `story`, `text`, or `content`. You can pass a direct path to the CSV file or a directory containing a training CSV.
2. **GloVe Embeddings (Optional but Recommended)**: The script defaults to looking for `glove.twitter.27B.100d.txt`. If the file is not found, it will gracefully fall back to randomly initialized embeddings.

## Usage

The script is executed via the command line and supports three modes: `train`, `inference`, and `ablation`.

### 1. Training Mode

To train the model from scratch on your dataset:

```bash
python transformer.py --mode train --dataset_path /path/to/your/dataset.csv
```

**Key Training Arguments:**
- `--dataset_path` (Required): Path to your CSV dataset or directory.
- `--glove_path`: Path to GloVe vectors (default: `glove.twitter.27B.100d.txt`).
- `--model_save_path`: Path where the best model will be saved (default: `transformer_best.pth`).
- `--epochs`: Number of training epochs (default: 20).
- `--batch_size`: Batch size (default: 32).
- `--d_model`: Embedding dimension (default: 128).
- `--num_heads`: Number of attention heads (default: 2).
- `--head_dim`: Dimension per head (default: 64).
- `--context_len`: Maximum context window length (default: 64).
- `--lr`: Learning rate (default: 0.001).

**Example:**
```bash
python transformer.py --mode train --dataset_path data/stories.csv --epochs 30 --batch_size 64
```

During training, the script will:
- Save the best model checkpoints.
- Generate attention visualization maps (`attn_example*.png`).
- Save a loss curve plot (`transformer_loss_curve.png`).
- Generate sample texts after training completes.

### 2. Inference Mode

To generate text using a previously trained model:

```bash
python transformer.py --mode inference --dataset_path /path/to/dataset.csv --model_path transformer_best.pth --prompt "once upon a time"
```
*(Note: `--dataset_path` is still required here because the script checks it for the argument parser, though it mainly needs the vocabulary stored in the model checkpoint).*

**Key Inference Arguments:**
- `--model_path` (Required): Path to the saved `.pth` checkpoint.
- `--prompt`: The starting text for generation (default: `once upon a time`).
- `--max_new_tokens`: Maximum number of tokens to generate (default: 60).
- `--beam_size`: Beam width for search (default: 8).
- `--output_path`: Text file where generation results will be saved (default: `final_output.txt`).

### 3. Ablation Mode

To run a suite of ablation experiments comparing different model configurations (e.g., number of heads, context length, layer normalization):

```bash
python transformer.py --mode ablation --dataset_path /path/to/your/dataset.csv
```

This mode will sequentially train multiple model variants, perform a beam size comparison, and print a summary table of validation losses and perplexity scores for each variant.

## Example File Structure

```text
.
├── transformer.py          # Main implementation script
├── data/
│   └── stories.csv         # Your training data
├── glove.twitter.27B.100d.txt # (Optional) GloVe embeddings
└── README.md
```

## Output Artifacts

After running training, you can expect the following files to be generated:
- `transformer_best.pth`: The saved model weights and vocabulary.
- `transformer_loss_curve.png`: A plot showing train and validation loss across epochs.
- `attn_example_headX.png`: Visualizations of the self-attention weights.
- `final_output.txt` (after inference): The generated stories.
