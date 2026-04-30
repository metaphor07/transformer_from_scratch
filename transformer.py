import os
import glob
import math
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter


# ---------------------------------------------------------------------------
# 1.  Vocabulary helpers
# ---------------------------------------------------------------------------

PAD_TOKEN   = '<pad>'
UNK_TOKEN   = '<unk>'
BOS_TOKEN   = '<bos>'
EOS_TOKEN   = '<eos>'
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]

# A simple tokeniser that lowercases text and splits on whitespace. This keeps our code dependency-free, but in a real application you might want to use a more sophisticated tokenizer (e.g., from Hugging Face's tokenizers library) that can handle punctuation, subword units, etc.
def simple_tokenise(text: str):
    """Lower-case whitespace tokeniser – keeps it dependency-free."""
    return text.lower().split()


# Vocabulary class maps between words and integer indices, builds from tokenised sentences, and provides encoding/decoding methods. It also tracks special tokens and their indices for padding, unknown words, beginning of sequence, and end of sequence.
class Vocabulary:
    """Maps words <-> integer indices."""

    def __init__(self, min_freq: int = 2):
        self.min_freq  = min_freq
        self.word2idx  = {}
        self.idx2word  = {}
        self._built    = False

    def build_from_sentences(self, sentences):
        freq = Counter()
        for sent in sentences:
            freq.update(sent)

        # Special tokens get the first indices
        for tok in SPECIAL_TOKENS:
            idx = len(self.word2idx)
            self.word2idx[tok] = idx
            self.idx2word[idx]  = tok

        for word, count in freq.most_common():
            if count >= self.min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx]   = word

        self._built = True
        print(f"[Vocab] Built vocabulary: {len(self.word2idx)} tokens "
              f"(min_freq={self.min_freq})")

    @property
    def size(self):
        return len(self.word2idx)

    def encode(self, tokens):
        unk = self.word2idx[UNK_TOKEN]
        return [self.word2idx.get(t, unk) for t in tokens]

    def decode(self, indices):
        return [self.idx2word.get(i, UNK_TOKEN) for i in indices]

    @property
    def pad_idx(self):
        return self.word2idx[PAD_TOKEN]

    @property
    def bos_idx(self):
        return self.word2idx[BOS_TOKEN]

    @property
    def eos_idx(self):
        return self.word2idx[EOS_TOKEN]


# ---------------------------------------------------------------------------
# 2.  GloVe embedding loader
# ---------------------------------------------------------------------------

# def load_glove_vectors(glove_path: str):
#     """Returns {word: numpy float32 vector}."""
#     vectors = {}
#     with open(glove_path, 'r', encoding='utf-8') as fh:
#         for line in fh:
#             parts = line.rstrip().split()
#             word  = parts[0]
#             vec   = np.asarray(parts[1:], dtype='float32')
#             vectors[word] = vec
#     print(f"[GloVe] Loaded {len(vectors)} vectors.")
#     return vectors
def load_glove_vectors(glove_path: str):
    """Returns {word: numpy float32 vector}."""
    vectors = {}
    
    # --- NEW: Prevent crash if forgets the GloVe file ---
    if not os.path.exists(glove_path):
        print(f"[Warning] GloVe file '{glove_path}' not found! Falling back to random embeddings to prevent crash.")
        return vectors
    # -------------------------------------------------------

    with open(glove_path, 'r', encoding='utf-8') as fh:
        for line in fh:
            parts = line.rstrip().split()
            word  = parts[0]
            vec   = np.asarray(parts[1:], dtype='float32')
            vectors[word] = vec
    print(f"[GloVe] Loaded {len(vectors)} vectors.")
    return vectors

# """
# def build_embedding_matrix(vocab: Vocabulary, glove_vectors: dict, embed_dim: int):
#     """
#     Builds an (vocab_size x embed_dim) embedding matrix.
#     Words not found in GloVe get a random unit vector.
#     """
#     matrix  = np.random.randn(vocab.size, embed_dim).astype('float32') * 0.01
#     hits    = 0
#     for word, idx in vocab.word2idx.items():
#         if word in glove_vectors:
#             vec = glove_vectors[word]
#             if len(vec) == embed_dim:
#                 matrix[idx] = vec
#                 hits += 1
#     # Zero out the <pad> row so padding never contributes
#     matrix[vocab.pad_idx] = 0.0
#     print(f"[GloVe] Coverage: {hits}/{vocab.size} tokens found in GloVe.")
#     return matrix
# """
def build_embedding_matrix(vocab: Vocabulary, glove_vectors: dict, embed_dim: int):
    """
    Builds an (vocab_size x embed_dim) embedding matrix.
    Dynamically pads or truncates GloVe vectors to match the Transformer's d_model.
    """
    matrix  = np.random.randn(vocab.size, embed_dim).astype('float32') * 0.01
    hits    = 0
    
    for word, idx in vocab.word2idx.items():
        if word in glove_vectors:
            vec = glove_vectors[word]
            
            # --- THE FIX: Dynamically adapt the GloVe vector size ---
            if len(vec) < embed_dim:
                # Pad with zeros (e.g., 100d GloVe -> 128d Transformer)
                adapted_vec = np.pad(vec, (0, embed_dim - len(vec)), 'constant')
            elif len(vec) > embed_dim:
                # Truncate if GloVe is larger than Transformer
                adapted_vec = vec[:embed_dim]
            else:
                adapted_vec = vec
                
            matrix[idx] = adapted_vec
            hits += 1
            
    # Zero out the <pad> row so padding never contributes
    matrix[vocab.pad_idx] = 0.0
    print(f"[GloVe] Coverage: {hits}/{vocab.size} tokens found in GloVe and adapted to {embed_dim}d.")
    return matrix


# ---------------------------------------------------------------------------
# 3.  Positional encoding  (sinusoidal, fixed)
# ---------------------------------------------------------------------------

def build_sinusoidal_pos_encoding(context_len: int, d_model: int):
    """Returns a (context_len x d_model) float32 tensor (non-trainable)."""
    pe       = np.zeros((context_len, d_model), dtype='float32')
    position = np.arange(context_len)[:, None]                     # (T, 1)
    div_term = np.exp(np.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    return torch.tensor(pe)   # shape: (T, d_model)


# ---------------------------------------------------------------------------
# 4.  Multi-head masked self-attention  (from scratch – no nn.MultiheadAttention)
# ---------------------------------------------------------------------------

class MultiHeadMaskedSelfAttention(nn.Module):
    """
    Multi-head dot-product self-attention with causal mask.

    Equations (per head h):
        Q_h = X W_Q_h,   K_h = X W_K_h,   V_h = X W_V_h
        A_h = softmax( (Q_h K_h^T / sqrt(d_k))  + causal_mask )
        head_h = A_h V_h
    Concat all heads then project:
        output = concat(head_1, ..., head_H) W_O
    """

    def __init__(self, d_model: int, num_heads: int, head_dim: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads  = num_heads
        self.head_dim   = head_dim
        self.scale      = math.sqrt(head_dim)

        # Per-head Q, K, V projection weights  –  defined as raw Parameters
        # to make the from-scratch nature explicit
        self.W_Q = nn.ParameterList([
            nn.Parameter(torch.randn(d_model, head_dim) * 0.02)
            for _ in range(num_heads)
        ])
        self.W_K = nn.ParameterList([
            nn.Parameter(torch.randn(d_model, head_dim) * 0.02)
            for _ in range(num_heads)
        ])
        self.W_V = nn.ParameterList([
            nn.Parameter(torch.randn(d_model, head_dim) * 0.02)
            for _ in range(num_heads)
        ])

        # Output projection  (concat_dim -> d_model)
        concat_dim  = num_heads * head_dim
        self.W_O    = nn.Parameter(torch.randn(concat_dim, d_model) * 0.02)
        self.b_O    = nn.Parameter(torch.zeros(d_model))

        self.dropout = nn.Dropout(dropout)

        # Store attention weights for later visualisation
        self.last_attn_weights = None   # list of (T, T) tensors, one per head

    def forward(self, x, causal_mask=None):
        """
        x           : (batch, seq_len, d_model)
        causal_mask : (seq_len, seq_len) bool or float, -inf for masked positions
        Returns     : (batch, seq_len, d_model)
        """
        B, T, _   = x.shape
        head_outs = []
        attn_store = []

        for h in range(self.num_heads):
            Q = x @ self.W_Q[h]   # (B, T, head_dim)
            K = x @ self.W_K[h]
            V = x @ self.W_V[h]

            # Scaled dot-product scores
            scores = (Q @ K.transpose(-2, -1)) / self.scale   # (B, T, T)

            # Apply causal mask: positions that should not be attended to
            # receive -1e9 so that softmax gives them ~0 weight
            if causal_mask is not None:
                scores = scores + causal_mask.unsqueeze(0)    # broadcast over batch

            attn_weights = torch.softmax(scores, dim=-1)      # (B, T, T)
            attn_weights = self.dropout(attn_weights)

            attn_store.append(attn_weights.detach())           # save for viz
            head_outs.append(attn_weights @ V)                 # (B, T, head_dim)

        self.last_attn_weights = attn_store

        # Concatenate heads and project back to d_model
        concat  = torch.cat(head_outs, dim=-1)   # (B, T, num_heads * head_dim)
        output  = concat @ self.W_O + self.b_O   # (B, T, d_model)
        return output


# ---------------------------------------------------------------------------
# 5.  Decoder-only Transformer  (single layer)
# ---------------------------------------------------------------------------

# The DecoderOnlyTransformer class implements a single-layer autoregressive decoder-only Transformer architecture. It consists of a token embedding layer (optionally trainable), a fixed sinusoidal positional encoding, a multi-head masked self-attention block, an optional layer normalization step, and an output projection layer that maps the hidden states to vocabulary logits. The forward method processes input token IDs through these components, applying the causal mask to ensure autoregressive behavior. The class also stores
class DecoderOnlyTransformer(nn.Module):
    """
    Single-layer autoregressive decoder-only Transformer.

    Components (in order):
      token_embedding  (vocab_size x d_model)  – optionally trainable
      + fixed sinusoidal positional_embedding
      -> MultiHeadMaskedSelfAttention
      -> residual connection  (x = x + attn_out)
      -> optional LayerNorm   (ablation flag)
      -> output_projection  (d_model -> vocab_size)
    """
    # The constructor initializes all the components of the Transformer, including the token embedding layer (which can be initialized with pre-trained GloVe vectors and optionally set to be trainable), the fixed sinusoidal positional encoding, the multi-head masked self-attention block, an optional layer normalization step for ablation studies, and the output projection layer that maps the hidden states to vocabulary logits. It also pre-builds a causal mask for the maximum context length to ensure efficient masking during the forward pass.
    def __init__(
        self,
        vocab_size:   int,
        d_model:      int,
        num_heads:    int,
        head_dim:     int,
        context_len:  int,
        embed_matrix: np.ndarray,      # pre-built from GloVe
        trainable_embeddings: bool = False,
        use_layer_norm:       bool = False,
        attn_dropout:         float = 0.1,
    ):
        super().__init__()
        self.d_model     = d_model
        self.context_len = context_len
        self.use_ln      = use_layer_norm

        # ----- Token embedding -----
        weight = torch.tensor(embed_matrix, dtype=torch.float32)
        self.token_emb = nn.Embedding.from_pretrained(
            weight,
            freeze=(not trainable_embeddings),
        )

        # ----- Positional embedding (always fixed / non-trainable) -----
        pos_enc = build_sinusoidal_pos_encoding(context_len, d_model)
        self.register_buffer('pos_enc', pos_enc)   # not a parameter

        # ----- Attention block -----
        self.attention = MultiHeadMaskedSelfAttention(
            d_model, num_heads, head_dim, dropout=attn_dropout
        )

        # ----- Optional layer normalisation (ablation) -----
        if use_layer_norm:
            self.layer_norm = nn.LayerNorm(d_model)

        # ----- Output projection -----
        self.output_proj = nn.Linear(d_model, vocab_size, bias=True)

        # ----- Pre-build the causal mask for the maximum context length -----
        self._causal_mask = self._make_causal_mask(context_len)

    # ------------------------------------------------------------------
    # The _make_causal_mask method creates an upper-triangular matrix filled with -inf (or a large negative value) to ensure that each position in the sequence can only attend to itself and previous positions, effectively preventing attention to future tokens during training and inference. This mask is pre-computed for the maximum context length and stored as a buffer for efficient reuse during the forward pass.
    def _make_causal_mask(self, size: int):
        """
        Upper-triangular matrix filled with -1e9 so that position i
        cannot attend to positions j > i (future tokens).
        Shape: (size, size)
        """
        mask = torch.full((size, size), float('-inf'))
        mask = torch.triu(mask, diagonal=1)     # keep upper triangle (excluding diagonal)
        return mask

    # ------------------------------------------------------------------
    # The forward method takes a batch of token IDs, embeds them, adds positional encodings, applies the multi-head masked self-attention with the appropriate causal mask for the sequence length, optionally applies layer normalization, and finally projects the hidden states to logits over the vocabulary. The method ensures that the input sequence length does not exceed the maximum context length defined for the model.
    def forward(self, token_ids):
        """
        token_ids : (batch, seq_len)  –  seq_len <= context_len
        Returns   : logits (batch, seq_len, vocab_size)
        """
        B, T = token_ids.shape
        assert T <= self.context_len, (
            f"Input length {T} exceeds context window {self.context_len}"
        )

        # Embed tokens and add positional encoding
        x = self.token_emb(token_ids)           # (B, T, d_model)
        x = x + self.pos_enc[:T].unsqueeze(0)   # broadcast positional enc

        # Causal mask for this sequence length
        causal_mask = self._causal_mask[:T, :T].to(x.device)

        # Attention + residual
        attn_out = self.attention(x, causal_mask)
        x = x + attn_out                         # residual connection

        # Optional layer norm (post-attention)
        if self.use_ln:
            x = self.layer_norm(x)

        # Logits over vocabulary
        logits = self.output_proj(x)             # (B, T, vocab_size)
        return logits

    # ------------------------------------------------------------------

    # The get_attention_maps method provides access to the attention weight tensors that were stored during the last forward pass. These tensors contain the attention weights for each head and can be used for visualisation or analysis of the model's attention patterns.
    def get_attention_maps(self):
        """Returns the attention weight tensors stored during the last forward pass."""
        return self.attention.last_attn_weights


# ---------------------------------------------------------------------------
# 6.  Dataset helper
# ---------------------------------------------------------------------------

class StoryDataset(torch.utils.data.Dataset):
    """
    Reads stories from a CSV, tokenises, and returns fixed-length chunks.
    Each sample is (input_ids, target_ids) where target = input shifted by 1.
    Teacher forcing: at step t, input is token[t], target is token[t+1].
    """

    def __init__(self, token_sequences, context_len: int, pad_idx: int):
        self.context_len = context_len
        self.pad_idx     = pad_idx
        self.samples     = []

        for seq in token_sequences:
            # Chunk the sequence into non-overlapping windows of context_len+1
            # (+1 because we need one extra token to form the target)
            for start in range(0, len(seq) - 1, context_len):
                chunk = seq[start: start + context_len + 1]
                if len(chunk) < 2:
                    continue
                self.samples.append(chunk)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        chunk      = self.samples[idx]
        inp        = chunk[:-1]
        tgt        = chunk[1:]
        # Pad to context_len
        pad_len    = self.context_len - len(inp)
        inp        = inp  + [self.pad_idx] * pad_len
        tgt        = tgt  + [self.pad_idx] * pad_len
        return (
            torch.tensor(inp, dtype=torch.long),
            torch.tensor(tgt, dtype=torch.long),
        )


# ---------------------------------------------------------------------------
# 7.  Training and evaluation loops
# ---------------------------------------------------------------------------

# The run_one_epoch function performs a single epoch of training or validation. It iterates over the data loader, moves inputs and targets to the specified device, and computes the model's logits. For training, it calculates the loss, backpropagates, applies gradient clipping, and updates the model parameters using the optimiser. It also keeps track of the total loss and the number of non-padding tokens to compute the average loss and perplexity at the end of the epoch.
def run_one_epoch(model, loader, criterion, optimiser, device,
                  pad_idx, is_train: bool):
    """Single epoch of training or validation."""
    model.train(is_train)
    total_loss   = 0.0
    total_tokens = 0

    for inp, tgt in loader:
        inp, tgt = inp.to(device), tgt.to(device)

        with torch.set_grad_enabled(is_train):
            logits = model(inp)                              # (B, T, V)
            B, T, V = logits.shape

            # Flatten for cross-entropy
            logits_flat = logits.reshape(B * T, V)
            tgt_flat    = tgt.reshape(B * T)

            loss = criterion(logits_flat, tgt_flat)          # ignores pad via ignore_index

        if is_train:
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()

        # Count real (non-padding) tokens for perplexity
        non_pad     = (tgt_flat != pad_idx).sum().item()
        total_loss  += loss.item() * non_pad
        total_tokens += non_pad

    avg_loss   = total_loss / max(total_tokens, 1)
    perplexity = math.exp(min(avg_loss, 20))   # clip to avoid overflow
    return avg_loss, perplexity


def train_model(
    model, train_loader, val_loader, vocab,
    device, epochs, lr, model_save_path
):
    """Full training loop with loss curve tracking."""
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    optimiser = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    train_losses, val_losses     = [], []
    train_ppls,   val_ppls       = [], []
    best_val_loss = float('inf')

    print(f"\n{'='*60}")
    print(f"  Training: {epochs} epochs, lr={lr}, device={device}")
    print(f"{'='*60}")

    for epoch in range(1, epochs + 1):
        tr_loss, tr_ppl  = run_one_epoch(
            model, train_loader, criterion, optimiser, device,
            vocab.pad_idx, is_train=True
        )
        val_loss, val_ppl = run_one_epoch(
            model, val_loader, criterion, None, device,
            vocab.pad_idx, is_train=False
        )
        scheduler.step()

        train_losses.append(tr_loss);  val_losses.append(val_loss)
        train_ppls.append(tr_ppl);     val_ppls.append(val_ppl)

        print(f"  Epoch {epoch:>3}/{epochs} | "
              f"Train Loss: {tr_loss:.4f}  PPL: {tr_ppl:.2f} | "
              f"Val Loss: {val_loss:.4f}  PPL: {val_ppl:.2f}")

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # torch.save(model.state_dict(), model_save_path)
            save_dir = os.path.dirname(model_save_path)
            if save_dir:  # Only create if a directory is actually specified
                os.makedirs(save_dir, exist_ok=True)
            torch.save({
                "model_state": model.state_dict(),
                "vocab_word2idx": vocab.word2idx,
                "vocab_idx2word": vocab.idx2word
            }, model_save_path)

    print(f"\n  Best val loss: {best_val_loss:.4f}")
    print(f"  Final train PPL: {train_ppls[-1]:.2f}  |  Final val PPL: {val_ppls[-1]:.2f}")

    _save_loss_curve(train_losses, val_losses, save_path='transformer_loss_curve.png')
    return train_losses, val_losses, train_ppls, val_ppls


# helper function to plot and save the training and validation loss curves over epochs. It creates a line plot with epochs on the x-axis and loss values on the y-axis, showing both training and validation losses for comparison. The plot is saved as a PNG file, and a message is printed to confirm the save location.
def _save_loss_curve(train_losses, val_losses, save_path='transformer_loss_curve.png'):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_losses, label='Train Loss')
    ax.plot(val_losses,   label='Val Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Cross-Entropy Loss')
    ax.set_title('Transformer – Training & Validation Loss')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  Loss curve saved to {save_path}")


# ---------------------------------------------------------------------------
# 8.  Beam search inference
# ---------------------------------------------------------------------------

def beam_search_generate(
    model,
    prompt_ids: list,
    vocab: Vocabulary,
    device,
    max_new_tokens: int = 50,
    beam_size: int = 8,
):
    """
    Beam search for autoregressive text generation.

    State: (token_id_sequence, cumulative_log_prob)
    At each step we expand every beam by all vocab tokens,
    keep the top-beam_size candidates, and stop when EOS is generated
    or max_new_tokens is reached.
    """
    model.eval()
    eos_idx = vocab.eos_idx
    ctx_len = model.context_len

    # Each beam: (log_prob, list_of_token_ids, finished)
    beams = [(0.0, list(prompt_ids), False)]

    with torch.no_grad():
        for _ in range(max_new_tokens):
            if all(b[2] for b in beams):
                break   # all beams have finished

            candidates = []
            for log_prob, seq, finished in beams:
                if finished:
                    candidates.append((log_prob, seq, True))
                    continue

                # Truncate to context window
                context = seq[-ctx_len:]
                inp_t   = torch.tensor([context], dtype=torch.long).to(device)

                logits  = model(inp_t)               # (1, T, V)
                next_logits = logits[0, -1, :]       # (V,)

                # Convert to log-probabilities
                log_probs = torch.log_softmax(next_logits, dim=-1)

                # Take top beam_size tokens
                topk_log_probs, topk_ids = torch.topk(log_probs, k=beam_size)

                for k in range(beam_size):
                    new_token   = topk_ids[k].item()
                    new_log_p   = log_prob + topk_log_probs[k].item()
                    new_seq     = seq + [new_token]
                    is_done     = (new_token == eos_idx)
                    candidates.append((new_log_p, new_seq, is_done))

            # Keep the best beam_size candidates by log-prob
            candidates.sort(key=lambda x: x[0], reverse=True)
            beams = candidates[:beam_size]

    # Return the highest-scoring beam
    best_log_prob, best_seq, _ = beams[0]
    return best_seq


# The generate_text function serves as a wrapper around the beam search generation process. It takes a model, a prompt (as a list of tokens), the vocabulary, and generation parameters such as maximum new tokens and beam size. The function encodes the prompt into token IDs, calls the beam search function to generate a sequence of token IDs, and then decodes the output back into a string while removing any special tokens. The final generated text is returned as a single string.
def generate_text(model, prompt_tokens, vocab, device,
                  max_new_tokens=60, beam_size=8):
    """Wrapper: tokenises prompt, runs beam search, returns string."""
    prompt_ids = vocab.encode(prompt_tokens)
    output_ids = beam_search_generate(
        model, prompt_ids, vocab, device,
        max_new_tokens=max_new_tokens,
        beam_size=beam_size,
    )
    # Decode, strip special tokens
    tokens = vocab.decode(output_ids)
    tokens = [t for t in tokens if t not in SPECIAL_TOKENS]
    return ' '.join(tokens)


# ---------------------------------------------------------------------------
# 9.  Attention visualisation
# ---------------------------------------------------------------------------

def visualise_attention(model, token_ids, vocab, save_prefix='attn'):
    """
    Plots the attention matrix for each head given a single input sequence.
    Saves one PNG per head.
    """
    model.eval()
    device = next(model.parameters()).device

    inp = torch.tensor([token_ids], dtype=torch.long).to(device)
    with torch.no_grad():
        model(inp)

    attn_maps = model.get_attention_maps()   # list of (1, T, T) tensors
    words     = vocab.decode(token_ids)

    for h, attn in enumerate(attn_maps):
        matrix = attn[0].cpu().numpy()   # (T, T)
        T      = matrix.shape[0]

        fig, ax = plt.subplots(figsize=(max(6, T * 0.4), max(5, T * 0.35)))
        im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1)
        ax.set_xticks(range(T)); ax.set_xticklabels(words, rotation=90, fontsize=8)
        ax.set_yticks(range(T)); ax.set_yticklabels(words, fontsize=8)
        ax.set_title(f'Attention Head {h+1}')
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        fname = f'{save_prefix}_head{h+1}.png'
        fig.savefig(fname)
        plt.close(fig)
        print(f"  Attention map saved: {fname}")


# ---------------------------------------------------------------------------
# 10.  Data loading helpers
# ---------------------------------------------------------------------------

# def load_stories(dataset_path: str):
#     """Reads the CSV and returns a list of story strings."""
#     df = pd.read_csv(dataset_path)
#     col = None
#     for candidate in ['story', 'text', 'content']:
#         if candidate in df.columns:
#             col = candidate
#             break
#     if col is None:
#         raise ValueError(f"Cannot find a story column in {dataset_path}. "
#                          f"Available: {list(df.columns)}")
#     stories = df[col].dropna().tolist()
#     print(f"[Data] Loaded {len(stories)} stories from column '{col}'.")
#     return stories
def load_stories(dataset_path: str):
    # --- SMART DIRECTORY HANDLING ---
    if os.path.isdir(dataset_path):
        csv_files = glob.glob(os.path.join(dataset_path, "*.csv"))
        if not csv_files:
            raise ValueError(f"No CSV file found in directory: {dataset_path}")
        
        # Smart search: Look specifically for the training file!
        train_files = [f for f in csv_files if 'train' in f.lower()]
        
        if train_files:
            dataset_path = train_files[0] # Grab the one with 'train' in the name
        else:
            dataset_path = csv_files[0]   # Fallback if they named it something weird
    # --------------------------------------------
        
    df = pd.read_csv(dataset_path)
    col = None
    for candidate in ['story', 'text', 'content']:
        if candidate in df.columns:
            col = candidate

            break
    if col is None:
        raise ValueError(f"Cannot find a story column in {dataset_path}. "
                         f"Available: {list(df.columns)}")
    stories = df[col].dropna().tolist()
    print(f"[Data] Loaded {len(stories)} stories from '{dataset_path}'.")
    return stories


# The prepare_data function takes a list of story strings, tokenizes them, builds a vocabulary based on the training portion of the data, encodes the tokenized stories into sequences of integer IDs (adding beginning-of-sequence and end-of-sequence tokens), and splits the data into training and validation datasets. It returns PyTorch Dataset objects for both training and validation, which can be used with DataLoader for batching during training.
def prepare_data(stories, vocab, context_len, val_fraction=0.1):
    """Tokenise, encode, and split into train/val datasets."""
    # Tokenise
    tokenised = [simple_tokenise(s) for s in stories]

    # Build vocab on training portion
    split_at = int(len(tokenised) * (1 - val_fraction))
    vocab.build_from_sentences(tokenised[:split_at])

    # Encode all stories:  <bos> tokens... <eos>
    bos, eos = vocab.bos_idx, vocab.eos_idx
    encoded  = [[bos] + vocab.encode(t) + [eos] for t in tokenised]

    train_seqs = encoded[:split_at]
    val_seqs   = encoded[split_at:]

    train_ds = StoryDataset(train_seqs, context_len, vocab.pad_idx)
    val_ds   = StoryDataset(val_seqs,   context_len, vocab.pad_idx)

    print(f"[Data] Train samples: {len(train_ds)},  Val samples: {len(val_ds)}")
    return train_ds, val_ds


# ---------------------------------------------------------------------------
# 11.  Model factory (used by both train and inference)
# ---------------------------------------------------------------------------

def build_model(
    vocab,
    glove_path,
    d_model         = 128,   # num_heads * head_dim = 2 * 64
    num_heads       = 2,
    head_dim        = 64,
    context_len     = 64,
    trainable_emb   = False,
    use_layer_norm  = False,
    attn_dropout    = 0.1,
    device          = 'cpu',
):
    """Loads GloVe, builds embedding matrix, instantiates the model."""
    glove_vecs   = load_glove_vectors(glove_path)
    embed_matrix = build_embedding_matrix(vocab, glove_vecs, d_model)

    model = DecoderOnlyTransformer(
        vocab_size            = vocab.size,
        d_model               = d_model,
        num_heads             = num_heads,
        head_dim              = head_dim,
        context_len           = context_len,
        embed_matrix          = embed_matrix,
        trainable_embeddings  = trainable_emb,
        use_layer_norm        = use_layer_norm,
        attn_dropout          = attn_dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Trainable parameters: {total_params:,}")
    return model


# ---------------------------------------------------------------------------
# 12.  Ablation runner
# ---------------------------------------------------------------------------

def run_ablation(
    label,
    vocab,
    train_ds,
    val_ds,
    glove_path,
    device,
    epochs,
    lr,
    batch_size,
    **model_kwargs,
):
    """Trains one ablation variant and returns final val loss + PPL."""
    print(f"\n{'*'*60}")
    print(f"  ABLATION: {label}")
    print(f"{'*'*60}")

    model = build_model(vocab, glove_path, device=device, **model_kwargs)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0
    )

    save_path = f"model_ablation_{label.replace(' ', '_')}.pth"
    _, val_losses, _, val_ppls = train_model(
        model, train_loader, val_loader, vocab,
        device, epochs, lr, save_path
    )
    return val_losses[-1], val_ppls[-1]


# ---------------------------------------------------------------------------
# 13.  CLI – argument parser
# ---------------------------------------------------------------------------

def get_args():
    parser = argparse.ArgumentParser(
        description='Decoder-only Transformer'
    )
    parser.add_argument('--mode',            type=str, required=True,
                        choices=['train', 'inference', 'ablation'])
    parser.add_argument('--dataset_path',    type=str, required=True)
    parser.add_argument('--model_save_path', type=str, default='transformer_best.pth')
    parser.add_argument('--model_path',      type=str, default=None,
                        help='Saved weights for inference/ablation comparison')
    parser.add_argument('--output_path',     type=str, default='final_output.txt')
    parser.add_argument('--glove_path',      type=str,
                        default='glove.twitter.27B.100d.txt')

    # Model hyper-parameters (base config)
    parser.add_argument('--d_model',     type=int,   default=128)
    parser.add_argument('--num_heads',   type=int,   default=2)
    parser.add_argument('--head_dim',    type=int,   default=64)
    parser.add_argument('--context_len', type=int,   default=64)
    parser.add_argument('--epochs',      type=int,   default=20)
    parser.add_argument('--lr',          type=float, default=1e-3)
    parser.add_argument('--batch_size',  type=int,   default=32)
    parser.add_argument('--beam_size',   type=int,   default=8)
    parser.add_argument('--min_freq',    type=int,   default=2)

    # Ablation flags
    parser.add_argument('--trainable_emb',   action='store_true')
    parser.add_argument('--use_layer_norm',  action='store_true')

    # Inference
    parser.add_argument('--prompt',      type=str,
                        default='once upon a time',
                        help='Prompt for text generation (inference mode)')
    parser.add_argument('--max_new_tokens', type=int, default=60)

    return parser.parse_args()


# ---------------------------------------------------------------------------
# 14.  Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    args   = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[System] Using device: {device}")

    # ---- Load and prepare data ----
    # stories = load_stories(args.dataset_path)
    # vocab   = Vocabulary(min_freq=args.min_freq)

    # train_ds, val_ds = prepare_data(
    #     stories, vocab,
    #     context_len   = args.context_len,
    #     val_fraction  = 0.1,
    # )
    vocab = Vocabulary(min_freq=args.min_freq)

    if args.mode == 'train' or args.mode == 'ablation':
        stories = load_stories(args.dataset_path)
    
        train_ds, val_ds = prepare_data(
            stories, vocab,
            context_len   = args.context_len,
            val_fraction  = 0.1,
        )

        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0
        )
        val_loader = torch.utils.data.DataLoader(
            val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0
        )

    # ----------------------------------------------------------------
    # TRAINING MODE
    # ----------------------------------------------------------------
    if args.mode == 'train':
        model = build_model(
            vocab,
            glove_path      = args.glove_path,
            d_model         = args.d_model,
            num_heads       = args.num_heads,
            head_dim        = args.head_dim,
            context_len     = args.context_len,
            trainable_emb   = args.trainable_emb,
            use_layer_norm  = args.use_layer_norm,
            device          = str(device),
        )

        tr_losses, val_losses, tr_ppls, val_ppls = train_model(
            model, train_loader, val_loader, vocab,
            device, args.epochs, args.lr, args.model_save_path
        )

        # ---- Attention visualisation on 2 training examples ----
        print("\n[Viz] Generating attention maps for 2 training examples...")
        # model.load_state_dict(torch.load(args.model_save_path, map_location=device))
        checkpoint = torch.load(args.model_save_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        for ex_idx, (sample_inp, _) in enumerate(train_loader):
            if ex_idx >= 2:
                break
            seq = sample_inp[0].tolist()   # take first item in the batch
            # Trim padding from the right
            seq_trimmed = [t for t in seq if t != vocab.pad_idx][:args.context_len]
            if len(seq_trimmed) == 0:
                continue
            visualise_attention(model, seq_trimmed, vocab,
                                save_prefix=f'attn_example{ex_idx+1}')

        # ---- Generate some example sentences ----
        print("\n[Gen] Example generations from trained model:")
        prompts = [
            ['once', 'upon', 'a', 'time'],
            ['the', 'little', 'girl'],
            ['one', 'day'],
        ]
        # model.load_state_dict(torch.load(args.model_save_path, map_location=device))
        checkpoint = torch.load(args.model_save_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        for p in prompts:
            out = generate_text(model, p, vocab, device,
                                max_new_tokens=args.max_new_tokens,
                                beam_size=args.beam_size)
            print(f"  Prompt: '{' '.join(p)}'")
            print(f"  Output: {out}\n")

    # ----------------------------------------------------------------
    # ABLATION MODE
    # ----------------------------------------------------------------
    elif args.mode == 'ablation':
        print("\n[Ablation] Running all ablation experiments...\n")
        results = {}

        # Baseline (same as training config)
        results['Baseline'] = run_ablation(
            'Baseline', vocab, train_ds, val_ds,
            args.glove_path, device, args.epochs, args.lr, args.batch_size,
            d_model=args.d_model, num_heads=2, head_dim=64,
            context_len=args.context_len,
        )

        # Ablation 1: 4 attention heads (d_model must match: 4 * 64 = 256)
        results['4 heads'] = run_ablation(
            '4 heads', vocab, train_ds, val_ds,
            args.glove_path, device, args.epochs, args.lr, args.batch_size,
            d_model=256, num_heads=4, head_dim=64,
            context_len=args.context_len,
        )

        # Ablation 2: Trainable embeddings
        results['Trainable emb'] = run_ablation(
            'Trainable emb', vocab, train_ds, val_ds,
            args.glove_path, device, args.epochs, args.lr, args.batch_size,
            d_model=args.d_model, num_heads=2, head_dim=64,
            context_len=args.context_len, trainable_emb=True,
        )

        # Ablation 3: Larger context window (128)
        results['Context 128'] = run_ablation(
            'Context 128', vocab, train_ds, val_ds,
            args.glove_path, device, args.epochs, args.lr, args.batch_size,
            d_model=args.d_model, num_heads=2, head_dim=64,
            context_len=128,
        )

        # Ablation 4: Layer normalisation
        results['LayerNorm'] = run_ablation(
            'LayerNorm', vocab, train_ds, val_ds,
            args.glove_path, device, args.epochs, args.lr, args.batch_size,
            d_model=args.d_model, num_heads=2, head_dim=64,
            context_len=args.context_len, use_layer_norm=True,
        )

        # Ablation 5: Beam size comparison  (train a single model, compare beam sizes)
        print("\n[Ablation 5] Beam size comparison (beam=8 vs 16 vs 32)...")
        base_model = build_model(
            vocab, args.glove_path,
            d_model=args.d_model, num_heads=2, head_dim=64,
            context_len=args.context_len, device=str(device)
        )
        # base_model.load_state_dict(
        #     torch.load(args.model_save_path, map_location=device)
        # )
        checkpoint = torch.load(args.model_save_path, map_location=device)
        base_model.load_state_dict(checkpoint["model_state"])
        for bsz in [8, 16, 32]:
            out = generate_text(base_model, ['once', 'upon', 'a', 'time'],
                                vocab, device, max_new_tokens=50, beam_size=bsz)
            print(f"  Beam {bsz}: {out}")

        # Print summary table
        print("\n{'='*55}")
        print(f"{'Ablation':<25} | {'Val Loss':>10} | {'Val PPL':>10}")
        print('-' * 55)
        for name, (vloss, vppl) in results.items():
            print(f"  {name:<23} | {vloss:>10.4f} | {vppl:>10.2f}")
        print('=' * 55)

    # ----------------------------------------------------------------
    # INFERENCE MODE
    # ----------------------------------------------------------------
    elif args.mode == 'inference':
        assert args.model_path is not None, "--model_path required for inference"

        checkpoint = torch.load(args.model_path, map_location=device)
        print(checkpoint.keys())

        # Restore vocabulary
        vocab.word2idx = checkpoint["vocab_word2idx"]
        vocab.idx2word = checkpoint["vocab_idx2word"]

        # Rebuild model with the same config used during training
        model = build_model(
            vocab,
            glove_path      = args.glove_path,
            d_model         = args.d_model,
            num_heads       = args.num_heads,
            head_dim        = args.head_dim,
            context_len     = args.context_len,
            trainable_emb   = args.trainable_emb,
            use_layer_norm  = args.use_layer_norm,
            device          = str(device),
        )
        # model.load_state_dict(torch.load(args.model_path, map_location=device))
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        print(f"[Inference] Loaded model from {args.model_path}")

        # Generate from the provided prompt
        prompt_tokens = simple_tokenise(args.prompt)
        output_text   = generate_text(
            model, prompt_tokens, vocab, device,
            max_new_tokens = args.max_new_tokens,
            beam_size      = args.beam_size,
        )

        # Also generate from a few default prompts for the report
        report_prompts = [
            args.prompt,
            'once upon a time',
            'the little boy ran',
            'she smiled and said',
        ]
        lines = [f"Beam size: {args.beam_size}\n"]
        for p in report_prompts:
            out = generate_text(model, simple_tokenise(p), vocab, device,
                                max_new_tokens=args.max_new_tokens,
                                beam_size=args.beam_size)
            lines.append(f"Prompt : {p}")
            lines.append(f"Output : {out}")
            lines.append('')

        # Save to output file
        with open(args.output_path, 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(lines))
        print(f"[Inference] Generated text saved to {args.output_path}")
        print(f"\nSample output:\n  {output_text}")
