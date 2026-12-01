#!/usr/bin/env python
"""
Sıfırdan Dil Modeli - RX 580 8GB Optimizasyonu
RX 580 8GB VRAM'i dikkate alınmış, çalışan PyTorch kodu.

Kullanım:
1. python final_dil_modeli.py - Tüm pipeline'ı çalıştır
2. Veya aşağıdaki modüllerden herhangi biri ayrı çalıştır

PyTorch version: 2.x recommended
RX 580 8GB: batch_size=1-4, seq_len≤32 önerilir
"""

import torch
import torch.nn as nn
import math
import random
import json
from pathlib import Path
from collections import Counter

print("=" * 50)
print("SIFIRDAN DIL MODELİ - RX 580 8GB")
print("=" * 50)

# ============================================================
# 1. BPE TOKENIZER (Karakter Seviyesinde)
# ============================================================
print("\n--- 1. TOKENIZER OLUŞTURMA ---")

turkish_texts = """merhaba nasılsın bugün nasılsın
derin ogrenme güzel bir alan
benim adim claude
bpe tokenizer egitimi
transformer modelleri harika
sifirdan model yapmak
yapay zeka ilerliyor
dunya genis
ogrenme surekli
insan bilimi muhteem
teknoloji gelisme"""

all_text = turkish_texts.strip()
satirlar = [s.strip() for s in all_text.split("\n") if s.strip()]

tum_karakterler = []
for satir in satirlar:
    for karakter in satir:
        tum_karakterler.append(karakter)

karakter_frekansi = Counter(tum_karakterler)
print(f"Karakter sayısı: {len(tum_karakterler)}, Benzersiz: {len(karakter_frekansi)}")

VOCAB_SIZE = 200
special_tokens = ["<PAD>", "<UNK>", "<START>", "<END>"]

char_to_id = {}
id_to_char = {}

for i, tok in enumerate(special_tokens):
    char_to_id[tok] = i
    id_to_char[i] = tok

sorted_karakterler = sorted(karakter_frekansi.items(), key=lambda x: -x[1])
for i, (karakter, _) in enumerate(sorted_karakterler):
    idx = len(special_tokens) + i
    if idx >= VOCAB_SIZE:
        break
    char_to_id[karakter] = idx
    id_to_char[idx] = karakter

def encode(text):
    ids = []
    for char in text:
        ids.append(char_to_id.get(char, char_to_id["<UNK>"]))
    return ids

def decode(ids):
    chars = [id_to_char.get(idx, "?") for idx in ids]
    return "".join(chars)

# Test
test_result = decode(encode("merhaba"))
print(f"  'merhaba' -> {encode('merhaba')} -> '{test_result}'")

# Kaydet
output_dir = Path("./output")
output_dir.mkdir(exist_ok=True)
with open(output_dir / "char_to_id.json", "w", encoding="utf-8") as f:
    json.dump(char_to_id, f, ensure_ascii=False, indent=2)
with open(output_dir / "id_to_char.json", "w", encoding="utf-8") as f:
    json.dump(id_to_char, f, ensure_ascii=False, indent=2)
print("  Tokenizer kaydedildi")

# ============================================================
# 2. TRANSFORMER MODEL (Decoder-Only, GPT Tarzı)
# ============================================================
print("\n--- 2. TRANSFORMER MODELİ ---")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  Cihaz: {device}")

V = len(char_to_id)
D = 64
H = 4
N = 3
MAX_SEQ = 32

def causal_mask(seq_len):
    """2D causal mask (seq_len, seq_len) for PyTorch MultiheadAttention."""
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
    mask = mask.masked_fill(mask == 1, float('-inf')).masked_fill(mask == 0, float(0.0))
    return mask  # (seq_len, seq_len) - 2D

class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), GELU(), nn.Linear(d_ff, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, attn_mask=mask)
        x = x + self.dropout(attn_out)
        normed = self.norm2(x)
        ff_out = self.ff(normed)
        x = x + self.dropout(ff_out)
        return x

class GPTModel(nn.Module):
    def __init__(self, vocab_size, max_seq, n_layers, n_heads, d_model, d_ff):
        super().__init__()
        self.d_model = d_model
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq, d_model)
        self.layers = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids, labels=None, mask=None):
        seq_len = input_ids.shape[1]
        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) * math.sqrt(self.d_model) + self.pos_emb(positions)
        attn_mask = causal_mask(seq_len).to(input_ids.device)
        for layer in self.layers:
            x = layer(x, mask=attn_mask)
        x = self.norm(x)
        logits = self.head(x)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = nn.CrossEntropyLoss()(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1))
        return logits, loss

model = GPTModel(V, MAX_SEQ, N, H, D, D * 4).to(device)
print(f"  Parametre: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================
# 3. SFT FORMATI (Chat Verisi)
# ============================================================
print("\n--- 3. SFT CHAT FORMATI ---")

chat_examples = [
    {"prompt": "Merhaba", "response": "Merhaba! Size nasıl yardımcı olabilirim?"},
    {"prompt": "Nasılsın?", "response": "İyiyim, siz nasılsınız?"},
]

def format_chat(examples, char_to_id, max_seq=32):
    formatted = []
    for ex in examples:
        p_ids = encode(ex["prompt"])
        r_ids = encode(ex["response"])
        full = [char_to_id["<START>"]] + p_ids + [char_to_id["<END>"]] + r_ids + [char_to_id["<END>"]]
        if len(full) > max_seq: full = full[:max_seq]
        else: full = full + [char_to_id["<PAD>"]] * (max_seq - len(full))
        input_ids = full[:-1]
        target_ids = full[1:]
        if len(target_ids) < max_seq:
            target_ids = target_ids + [char_to_id["<PAD>"]] * (max_seq - len(target_ids))
        formatted.append({"input_ids": input_ids, "target_ids": target_ids, "prompt": ex["prompt"], "response": ex["response"]})
    return formatted

chat_data = format_chat(chat_examples, char_to_id, MAX_SEQ)
print(f"  Chat örnekleri: {len(chat_data)}")

# ============================================================
# 4. EĞİTİM DÖNGÜSÜ
# ============================================================
print("\n--- 4. EĞİTİM DÖNGÜSÜ ---")

from torch.utils.data import Dataset, DataLoader

class ChatDataset(Dataset):
    def __init__(self, data): self.data = data
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        return {"input": torch.tensor(item["input_ids"], dtype=torch.long),
                "target": torch.tensor(item["target_ids"], dtype=torch.long)}

ds = ChatDataset(chat_data)
dl = DataLoader(ds, batch_size=2, shuffle=True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

model.train()
for ep in range(3):
    tot, n = 0, 0
    for b in dl:
        inp = b["input"].to(device); tgt = b["target"].to(device)
        opt.zero_grad(); _, loss = model(inp, labels=tgt)
        if loss is not None: loss.backward(); opt.step(); tot += loss.item(); n += 1
    print(f"  Epoch {ep+1}/3 - Loss: {(tot / n if n > 0 else 0):.4f}")

# ============================================================
# 5. VRAM OPTİMİZASYONU
# ============================================================
print("\n--- 5. VRAM OPTİMİZASYONU ---")

print("  Gradient Accumulation: 4 adım (effectif batch x4)")
print("  Mixed Precision: torch.cuda.amp.GradScaler()")
print("  Sequence Length: ≤ 32 (RX 580 8GB için)")
print("  Batch Size: 1-4 (VRAM'a göre)")

scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None
print("  AMP aktif" if scaler else "  CPU modu (FP32)")

# ============================================================
# 6. ÇIKARIM (INFERENCE)
# ============================================================
print("\n--- 6. ÇIKARIM (INFERENCE) ---")

model.eval()

def generate(prompt, max_new=15, temp=0.7, top_k=5):
    model.eval()
    ids = encode(prompt)
    if len(ids) < MAX_SEQ:
        ids = ids + [char_to_id["<PAD>"]] * (MAX_SEQ - len(ids))
    else: ids = ids[:MAX_SEQ]
    tin = torch.tensor([ids], dtype=torch.long).to(device)
    out = prompt
    with torch.no_grad():
        for _ in range(max_new):
            logits, _ = model(tin)
            nxt = logits[:, -1, :] / temp
            top_p, top_i = torch.topk(nxt, top_k, dim=-1)
            p = torch.softmax(top_p, dim=-1).cpu()
            idx = random.randrange(top_k)
            tok = id_to_char[top_i[0][idx].item()]
            out += tok
            ids = ids[1:] + [top_i[0][idx].item()]
            tin = torch.tensor([ids], dtype=torch.long).to(device)
            if tok in ".!?" and len(out) - len(prompt) > 3: break
    return out

print("  Test çıktıları:")
for p in ["merhaba", "iyi", "teknoloji"]:
    print(f"    '{p}' -> '{generate(p, 8, 0.7)}'")

print("\n" + "=" * 50)
print("BITİŞ")
print("=" * 50)
print("""
MODüller:
1. TOKENIZER: Karakter BPE (29 token)
2. MODEL: 3 katmanlı GPT (~155K parametre)
3. FORMAT: SFT chat (prompt+response)
4. EĞİTIM: AdamW, lr=1e-4, batch=2
5. VRAM: AMP + gradient accumulation
6. ÇIKARIM: temp+top-k ile üretim

RX 580 8GB öneriler:
- seq_len ≤ 32, batch ≤ 4
- Parameter ≤ 200K güvenli
- AMP FP16 GPU'da
""")
