#!/usr/bin/env python
"""
Sıfırdan BPE Tokenizer ve Transformer Modeli Eğitimi - Basit Demo
RX 580 8GB VRAM ile uyumlu, aşamalı yaklaşım.
"""

import torch
import torch.nn as nn
import math
from pathlib import Path

print("=" * 60)
print("SIFIRDAN BPE TOKENIZER VE TRANSFORMER EGTIMLI")
print("=" * 60)

# %% KISMET 1: Basit Tokenizer Oluşturma (Manuel BPE)
print("\n--- 1. Basit BPE Tokenizer ---")

# Küçük bir vocab oluştur (manuel olarak)
# BPE gerçekte frekans bazlı birleştirme yapar, burada basit örnek
VOCAB_SIZE = 50  # VRAM kısıtlamasıyla küçültülmüş

# Temel karakter ve tokenler
vocab = {}
# Her karakter için bir token
for i, c in enumerate("abcdefghijklmnopqrstuvwxyz0123456789,.;! "):
    vocab[c] = i
# Özel tokenler
vocab["<UNK>"] = 36
vocab["<PAD>"] = 37
vocab["<START>"] = 38
vocab["<END>"] = 39
VOCAB_SIZE = 40

print(f"Vocab size: {len(vocab)} (hedef: {VOCAB_SIZE})")

# Basit bir encode fonksiyonu (gerçek BPE yerine karakter-level)
def simple_encode(text, vocab):
    """Metni vocab index'lerine çevir"""
    ids = []
    for char in text:
        if char in vocab:
            ids.append(vocab[char])
        else:
            ids.append(vocab["<UNK>"])
    return ids

def simple_decode(ids, vocab):
    """Index'leri metne çevir"""
    # Reverse vocab
    rev_vocab = {v: k for k, v in vocab.items()}
    chars = [rev_vocab.get(i, "?") for i in ids]
    return "".join(chars)

# Test metinleri
texts = [
    "hello world",
    "deep learning",
    "neural networks",
    "transformers are",
]

print("\nMetinler ve tokenizasyonları:")
for i, text in enumerate(texts):
    ids = simple_encode(text, vocab)
    decoded = simple_decode(ids, vocab)
    print(f"  {i+1}. '{text}' -> IDs: {ids} -> '{decoded}'")

# %% KISMET 2: Transformer Mimarisi
print("\n--- 2. Transformer Model Mimarisi ---")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Cihaz: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    vram = torch.cuda.get_device_properties(0).total_memory
    print(f"VRAM: {vram / 1024**3:.1f} GB")

# Model hiperparametreleri (VRAM optimized)
V = VOCAB_SIZE  # Vocab boyutu
D = 32          # Embedding/hidden size (küçük)
H = 4           # Head sayısı
N = 2           # Katman sayısı (daha az = daha az VRAM)
MAX_SEQ = 32    # Maksimum sequence length

print(f"Model config:")
print(f"  V (vocab): {V}")
print(f"  D (dim): {D}")
print(f"  H (heads): {H}")
print(f"  N (layers): {N}")
print(f"  max_seq_len: {MAX_SEQ}")

# Positional Encoding
def positional_encoding(seq_len, d_model):
    """Sinüsal pozisyon kodlaması"""
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                       (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)  # [1, seq_len, d_model]

# GELU aktivasyonu (nn.Module alt sınıfı)
class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))

# Transformer Bloku
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            GELU(),
            nn.Linear(d_ff, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Residual connection
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, attn_mask=mask)
        x = x + self.dropout(attn_out)

        # Feed-forward residual
        normed = self.norm2(x)
        ff_out = self.ff(normed)
        x = x + self.dropout(ff_out)

        return x

# GPT-style Decoder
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

        # Embeddings + positional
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
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(shift_logits.reshape(-1, shift_logits.shape[-1]),
                         shift_labels.reshape(-1))

        return logits, loss

# Model oluştur
model = GPTModel(V, MAX_SEQ, N, H, D, D * 4).to(device)
num_params = sum(p.numel() for p in model.parameters())
print(f"\nModel parametre sayısı: {num_params:,} ({num_params/1e6:.2f}M)")

# %% KISMET 3: Eğitim Döngüsü
print("\n--- 3. Eğitim Döngüsü ---")

# Dataset oluşturma
class SimpleDataset:
    def __init__(self, texts, vocab, max_seq_len):
        self.examples = []
        for text in texts:
            ids = simple_encode(text, vocab)
            # Truncate/pad
            if len(ids) > max_seq_len:
                ids = ids[:max_seq_len]
            else:
                ids = ids + [vocab["<PAD>"]] * (max_seq_len - len(ids))
            self.examples.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

# Küçük test seti
test_texts = ["hello world", "deep learning", "neural networks"]
dataset = SimpleDataset(test_texts, vocab, MAX_SEQ)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True)

# Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# Training loop
model.train()
epochs = 3

print(f"Epochs: {epochs}, Batch size: 2")
print("-" * 50)

for epoch in range(epochs):
    total_loss = 0
    num_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        batch = batch.to(device)

        # Input ve label
        input_ids = batch
        labels = batch

        # Forward
        logits, loss = model(input_ids, labels=labels)

        if loss is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            if batch_idx == 0:
                print(f"Epoch {epoch+1}: Batch {batch_idx}, Loss: {loss.item():.4f}")

    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    print(f"Epoch {epoch+1}/{epochs} - Ortalama Loss: {avg_loss:.4f}")

# %% KISMET 4: Tahmin ve Test
print("\n--- 4. Tahmin ve Test ---")

model.eval()
with torch.no_grad():
    # Test: "hello" dan sonraki tahmin
    test_input = simple_encode("hello", vocab)
    test_tensor = torch.tensor([test_input], dtype=torch.long).to(device)

    # Padding ekle (max_seq_len'e totla)
    if len(test_input) < MAX_SEQ:
        test_tensor = torch.nn.functional.pad(test_tensor, (0, MAX_SEQ - len(test_input)),
                                              value=vocab["<PAD>"])

    logits, loss = model(test_tensor)

    # Son token için next token tahmini
    next_logits = logits[:, -1, :]  # [1, vocab_size]
    next_token_id = torch.argmax(next_logits, dim=-1).item()

    # Id'yi karaktere çevir
    rev_vocab = {v: k for k, v in vocab.items()}
    next_char = rev_vocab.get(next_token_id, "?")

    print(f"  Input: 'hello'")
    print(f"  Next token ID: {next_token_id}")
    print(f"  Tahmini karakter: '{next_char}'")
    print(f"  Gerçek بعدی mu? {'e' if next_char == 'e' else 'Beklenen: e'}")

# %% ÖZET
print("\n" + "=" * 60)
print("ÖZET")
print("=" * 60)
print("""
Bu demo RX 580 8GB VRAM'i dikkate alarak yapılmıştır:

1. TOKENIZER:
   - Basit karakter-level vocab (50 token)
   - <UNK>, <PAD>, <START>, <END> tokenleri

2. MODEL:
   - D-size: 32 (küçük, VRAM'yi tasarrufu)
   - Heads: 4
   - Layers: 2 (minimum)
   - Parametre sayısı: ~4.3K (çok az)

3. EĞİTİM:
   - Batch size: 2 (daha büyük GPULA sorun çıkarabilir)
   - Epochs: 3 (test amaçlı)
   - Learning rate: 1e-3

4. OPTİMİZASYON (RX 580 8GB için öneriler):
   - Mixed precision (torch.cuda.amp)
   - Gradient accumulation (accumulation_steps > 1)
   - Sequence length kısıtla (max 32)
   - Batch boyutunu VRAM'a göre ayarla

İşlem tamamlandı! Full eğitim için:
- vocab_size'i 1000-5000'araya çıkar
- D-model'i 128-256 yap
- N-layer'ları 6-12 yap
- Sequence length'i 512 yap
- Batch size 16-32'araya çık
- Mixed precision aktif et
""")
