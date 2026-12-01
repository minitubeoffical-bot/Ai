#!/usr/bin/env python
"""
Sıfırdan Transformer Model Mimarisi Demo
RX 580 8GB VRAM ile uyumlu, küçük parametreli
"""

import torch
import torch.nn as nn
import math

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Cihaz: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Küçük model hyperparams (RX 580 8GB için)
V = 50       # vocab size
D = 32       # embedding dim
H = 4        # heads
N = 2        # layers
MAX_SEQ = 32 # seq len

print(f"Model config: V={V}, D={D}, H={H}, N={N}, max_seq={MAX_SEQ}")

# Positional encoding fonksiyonu
def pos_encoding(seq_len, d_model):
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)  # [1, seq_len, d_model]

# GELU aktivasyonu
def gelu(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))

# Transformer Bloku (Decoder-style)
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            gelu,
            nn.Linear(d_ff, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Residual connection + attention
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, attn_mask=mask)
        x = x + self.dropout(attn_out)

        # Residual connection + feed-forward
        normed = self.norm2(x)
        ff_out = self.ff(normed)
        x = x + self.dropout(ff_out)

        return x

# GPT-style Decoder Model
class GPTModel(nn.Module):
    def __init__(self, vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff):
        super().__init__()
        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ])
        self.norm_final = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids, labels=None, mask=None):
        seq_len = input_ids.shape[1]

        # Positional embeddings
        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0)
        tok_emb = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        pos_emb = self.position_embedding(positions)
        x = tok_emb + pos_emb

        # Transformer layers
        for layer in self.layers:
            x = layer(x, mask=mask)

        x = self.norm_final(x)
        logits = self.head(x)

        loss = None
        if labels is not None:
            # Shift logits and labels for next-token prediction
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(shift_logits.reshape(-1, shift_logits.shape[-1]),
                         shift_labels.reshape(-1))

        return logits, loss

# Model oluştur
model = GPTModel(V, MAX_SEQ, N, H, D, D * 4).to(device)
num_params = sum(p.numel() for p in model.parameters())
print(f"\nModel parametre sayısı: {num_params:,} ({num_params/1000:.1f}K)")

# Basit forward pass testi
test_input = torch.randint(0, V, (1, MAX_SEQ), device=device)
logits, loss = model(test_input)
print(f"Forward pass başarılı! Output shape: {logits.shape}")

print("\n✓ Model demo başarılı!")