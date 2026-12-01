#!/usr/bin/env python
"""
Claude Tarzı "Düşünen" Model - RX 580 8GB Optimizasyonu
Kelime seviyesinde metin üretimi - Claude gibi düşünen küçük bir model
"""

import torch
import torch.nn as nn
import math
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Cihaz: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# === MODEL HYPERPARAMETERS (RX 580 8GB optimize edildi) ===
V = 100      # Vocab size (kelime + karakter karışımı)
D = 64       # Embedding/hidden dimension (daha iyi anlam için 64)
H = 4        # Number of attention heads
N = 3        # Number of transformer layers
MAX_SEQ = 32 # Maximum sequence length

print(f"=== Claude Tarzı Model ===")
print(f"Config: V={V} vocab, D={D} dim, H={H} heads, N={N} layers")
print(f"RX 580 8GB optimized - keeping VRAM safe")

# === VOKAB OLUŞTURMA (Kelime + Karakter Karışımı) ===
# 0-49: Temel kelimeler
# 50-99: Karakterler ve işaretler

basic_words = [
    "the", "and", "to", "of", "a", "in", "is", "you", "that", "it",
    "he", "was", "for", "on", "are", "as", "with", "his", "they", "at"
]

word_to_id = {word: i for i, word in enumerate(basic_words)}
char_to_id = {}

for i, c in enumerate("abcdefghijklmnopqrstuvwxyz0123456789,.;! "):
    char_to_id[c] = 50 + i

full_vocab = {**word_to_id, **char_to_id}
V_actual = len(full_vocab)
print(f"Vocab büyüklüğü: {V_actual} (kelimeler: {len(basic_words)}, karakterler: {len(char_to_id)})")

id_to_word_rev = {v: k for k, v in full_vocab.items()}

# === POSİSYONAL ENCODING ===
def pos_encoding(seq_len, d_model):
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)

# === GELU AKTİVASYONU (nn.Module) ===
class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))

# === TRANSFORMER BLOKU ===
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
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, attn_mask=mask)
        x = x + self.dropout(attn_out)
        normed = self.norm2(x)
        ff_out = self.ff(normed)
        x = x + self.dropout(ff_out)
        return x

# === CLAUDE TARZI GPT MODELİ ===
class ClaudeLikeGPT(nn.Module):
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
        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0)
        tok_emb = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        pos_emb = self.position_embedding(positions)
        x = tok_emb + pos_emb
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

model = ClaudeLikeGPT(V, MAX_SEQ, N, H, D, D * 4).to(device)
num_params = sum(p.numel() for p in model.parameters())
print(f"\nModel parametre sayısı: {num_params:,} ({num_params/1000:.1f}K)")

# === CLAUDE LIKE YARATIM FONKSİYONU ===
def claude_like_generate(model, prompt_text, max_new_tokens=20, temperature=0.7):
    model.eval()

    # Prompt'tan token ids'yi oluştur (karakterlerden)
    input_ids = []
    for ch in prompt_text:
        if ch in char_to_id:
            input_ids.append(char_to_id[ch])
        else:
            input_ids.append(char_to_id.get(" ", 50))

    # Pad to max_seq
    if len(input_ids) < MAX_SEQ:
        input_ids = input_ids + [char_to_id[" "]] * (MAX_SEQ - len(input_ids))
    else:
        input_ids = input_ids[:MAX_SEQ]

    input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)

    generated_text = prompt_text

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, loss = model(input_tensor)

            # Son token için logits
            next_logits = logits[:, -1, :] / temperature

            # Probability distribution
            probs = torch.softmax(next_logits, dim=-1)

            # Top-k selection + temperature + random
            top_k = 5
            top_probs_val, top_idx = torch.topk(probs, top_k, dim=-1)

            # Temperature scaling
            scaled_probs = top_probs_val / temperature

            # Softmax over selected
            sel_probs = torch.softmax(scaled_probs, dim=-1)

            # Random selection
            rand_val = random.random()

            # sel_probs shape: [batch, top_k] -> [0] ile batch dim al
            cum_list = torch.softmax(sel_probs, dim=-1).tolist()[0]

            # Select token index (0 to top_k-1)
            selected = 0
            for i in range(len(cum_list)):
                if rand_val <= cum_list[i]:
                    selected = i
                    break

            # Get actual token id - top_idx shape [batch, top_k], selected index
            next_token_id = int(top_idx[0][selected])  # batch=0 index=selected

            # Id'yi karakter/kelimeye çevir
            next_token = id_to_word_rev.get(next_token_id, None)

            if next_token is None:
                next_token = random.choice(list(char_to_id.keys()))

            generated_text += next_token

            # Slide window: remove first, add new
            input_ids = input_ids[1:] + [next_token_id]
            input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)

    return generated_text

# === TESTİ ÇALİŞTIR ===
print("\n=== Metin Üretimi ===")

test_prompts = ["merhaba", "iyi", "bugün"]

for prompt in test_prompts:
    print(f"\n--- Prompt: '{prompt}' ---")
    generated = claude_like_generate(model, prompt, max_new_tokens=15, temperature=0.7)
    print(f"  Giriş:  '{prompt}'")
    print(f"  Çıkış:  '{generated}'")

print("\n" + "=" * 50)
print("Model test tamamlandı!")
print("=" * 50)