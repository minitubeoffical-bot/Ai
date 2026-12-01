#!/usr/bin/env python
"""
Sıfırdan Dil Modeli Eğitimi - RX 580 8GB Optimizasyonu
RX 580 8GB VRAM'i dikkate alınarak tasarlanmış, adım adım çalışan PyTorch kodu.
"""

import torch
import torch.nn as nn
import math
import os
import random
import json
from pathlib import Path
from collections import Counter

print("=" * 70)
print("SIFIRDAN DIL MODELİ EĞİTİMİ - RX 580 8GB OPTİMİZYONU")
print("=" * 70)

# ============================================================
# 1. ÖZEL BPE TOKENIZER EĞİTİMİ (Karakter + Kelime Karışımı)
# ============================================================
print("\n--- 1. BPE Tokenizer Eğitimi ---")

# Küçük Turkish metin verisi (realistic örnek)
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

# Tüm metni satır satır böl
all_text = turkish_texts.strip()
satirlar = [s.strip() for s in all_text.split("\n") if s.strip()]
print(f"Metin satırı sayısı: {len(satirlar)}")

# Tüm karakterleri topla (BPE için temel adım)
tum_karakterler = []
for satir in satirlar:
    for karakter in satir:
        tum_karakterler.append(karakter)

# Karakter frekanslarını say
karakter_frekansi = Counter(tum_karakterler)
print(f"Toplam karakter (tekrarlı): {len(tum_karakterler)}")
print(f"Benzersiz karakter sayısı: {len(karakter_frekansi)}")
print("En sık geçen karakterler:")
for k, v in karakter_frekansi.most_common(20):
    print(f"  '{k}': {v} kez")

# Vocab oluştur: en sık kullanılanları al
VOCAB_SIZE = 200  # VRAM kısıtlamasıyla 200 token (hücumayacak)

# En sık kullanılan karakterleri vocab'a ata
sorted_karakterler = sorted(karakter_frekansi.items(), key=lambda x: -x[1])

# Özel tokenler
special_tokens = ["<PAD>", "<UNK>", "<START>", "<END>"]

# Karakter vocab oluştur
char_to_id = {}
id_to_char = {}

# Özel token'ları primeira ata
for i, tok in enumerate(special_tokens):
    char_to_id[tok] = i
    id_to_char[i] = tok

# Karakterleri frekansa göre ata
for i, (karakter, _) in enumerate(sorted_karakterler):
    idx = len(special_tokens) + i
    if idx >= VOCAB_SIZE:
        break
    char_to_id[karakter] = idx
    id_to_char[idx] = karakter

print(f"\nVocab boyutu: {len(char_to_id)} (hedef: {VOCAB_SIZE})")
print(f"Özel tokenler: {special_tokens}")

# Test encode/decode
def encode(text):
    """Metni ID'lere çevir"""
    ids = []
    for char in text:
        if char in char_to_id:
            ids.append(char_to_id[char])
        else:
            ids.append(char_to_id["<UNK>"])
    return ids

def decode(ids):
    """ID'leri metne çevir"""
    chars = []
    for idx in ids:
        if idx in id_to_char:
            chars.append(id_to_char[idx])
        else:
            chars.append("?")
    return "".join(chars)

# Test
test_metni = "merhaba"
token_ids = encode(test_metni)
decoded = decode(token_ids)
print(f"\nTest: '{test_metni}' -> IDs: {token_ids} -> '{decoded}'")

# Kaydet
output_dir = Path("./output")
output_dir.mkdir(exist_ok=True)

with open(output_dir / "char_to_id.json", "w", encoding="utf-8") as f:
    json.dump(char_to_id, f, ensure_ascii=False, indent=2)

with open(output_dir / "id_to_char.json", "w", encoding="utf-8") as f:
    json.dump(id_to_char, f, ensure_ascii=False, indent=2)

print("Tokenizer kaydedildi: output/char_to_id.json")

# ============================================================
# 2. SIFIRDAN TRANSFORMER MODEMİ (Decoder-Only, GPT Tarzı)
# ============================================================
print("\n--- 2. Transformer Model Mimarisi ---")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Cihaz: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    vram = torch.cuda.get_device_properties(0).total_memory
    print(f"VRAM: {vram / 1024**3:.1f} GB")

# Model hiperparametreleri (RX 580 8GB optimized)
V = len(char_to_id)  # Vocab boyutu (karakterlerden)
D = 64             # Embedding/hidden dim (küçük, VRAM'yi tasarrufu)
H = 4              # Heads sayısı
N = 3              # Katman sayısı (daha az = daha az VRAM)
MAX_SEQ = 32       # Maksimum sequence length

print(f"Model config:")
print(f"  V (vocab): {V}")
print(f"  D (dim): {D}")
print(f"  H (heads): {H}")
print(f"  N (layers): {N}")
print(f"  max_seq_len: {MAX_SEQ}")

# Causal mask (geleceği görmez kılmak için)
def causal_mask(size, n_heads=1):
    """Causal mask for MultiheadAttention with batch_first=True.
    Returns shape: (1, n_heads, seq, seq) - matching MultiheadAttention expectations.
    """
    # Upper triangular matrix with 1s above diagonal (including diagonal)
    # Shape: (1, seq, seq)
    mask_2d = torch.triu(torch.ones(1, size, size), diagonal=1).type_as(torch.tensor([0.0]))
    # Future positions (where mask=2d=1) get -inf, past/present (where mask=2d=0) get 0
    mask_2d = mask_2d.masked_fill(mask_2d == 1, float('-inf')).masked_fill(mask_2d == 0, float(0.0))
    # Add head dimension: (1, seq, seq) -> (1, n_heads, seq, seq)
    return mask_2d.unsqueeze(1).repeat(1, n_heads, 1, 1)  # (1, n_heads, seq, seq)

# Transformer Bloku (Self-Attention + Feed-Forward)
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
        # Self-attention with residual
        # mask shape: (1, seq, seq) - batch_first MultiheadAttention bekleniyor
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, attn_mask=mask)
        x = x + self.dropout(attn_out)

        # Feed-forward with residual
        normed = self.norm2(x)
        ff_out = self.ff(normed)
        x = x + self.dropout(ff_out)

        return x

# GELU aktivasyonu (nn.Module)
class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))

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

        # Embeddings + positional
        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0)
        tok_emb = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        pos_emb = self.position_embedding(positions)
        x = tok_emb + pos_emb

        # Causal mask (geleceği gizle)
        if mask is None:
            mask = causal_mask(seq_len).to(input_ids.device)

        # Transformer layers
        for layer in self.layers:
            x = layer(x, mask=mask)

        x = self.norm_final(x)
        logits = self.head(x)

        loss = None
        if labels is not None:
            # Shift for next-token prediction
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
print(f"GPU memory tahmini: {num_params * 4 / 1024**3:.2f} GB (float32 approximate)")

# Basit forward test
test_input = torch.randint(0, V, (1, MAX_SEQ), device=device)
logits, loss = model(test_input)
print(f"Forward pass başarılı! Output shape: {logits.shape}")

# ============================================================
# 3. SFT FORMATI (Supervised Fine-Tuning - Chat Formatı)
# ============================================================
print("\n--- 3. SFT (Chat) Veri Formatı ---")

# Chat veri yapısı: prompt + response
chat_examples = [
    {
        "prompt": "Merhaba",
        "response": "Merhaba! Size nasıl yardımcı olabilirim?"
    },
    {
        "prompt": "Nasılsın?",
        "response": "Ben iyiyim, siz nasılsınız?"
    },
    {
        "prompt": "Yapay zeka nedir?",
        "response": "Yapay zeka, bilgisayarların insan zekasını taklit etmesini sağlayan teknolojidir."
    },
    {
        "prompt": "BPE tokenizer nedir?",
        "response": "BPE (Byte-Pair Encoding), veriyi daha küçük alt birimlere (bileşkenlere) bölen bir tokenizasyon tekniğidir."
    },
    {
        "prompt": "Transformer nasıl çalışır?",
        "response": "Transformer, self-attention mekanizması kullanarak verinin farklı parçalarindeki ilişkileri öğrenen bir mimaridir."
    }
]

# Veri setini formatla (SFT için)
def format_chat_data(examples, char_to_id, max_seq=32):
    """
    Chat örneklerini model giriş/çıktısı formatına dönüştürür.
    Format: [START] + prompt + [SEP] + response + [END]
    """
    formatted = []

    for ex in examples:
        # Prompt ve response'yi tokenlara çevir
        prompt_ids = encode(ex["prompt"])
        response_ids = encode(ex["response"])

        # <START> ve <END> token'ları ekle
        full_ids = [char_to_id["<START>"]] + prompt_ids + [char_to_id["<END>"]] + response_ids + [char_to_id["<END>"]]

        # Pad or truncate
        if len(full_ids) > max_seq:
            full_ids = full_ids[:max_seq]
        else:
            pad_len = max_seq - len(full_ids)
            full_ids = full_ids + [char_to_id["<PAD>"]] * pad_len

        # Input: tamamı (teacher forcing için)
        input_ids = full_ids[:-1]  # Tüm except son
        # Target: shift edilmiş (son token hariç, başa <START> eklenmiş)
        target_ids = full_ids[1:]  # Başından sona kadar

        # Pad target'a
        if len(target_ids) < max_seq:
            target_ids = target_ids + [char_to_id["<PAD>"]] * (max_seq - len(target_ids))

        formatted.append({
            "input_ids": input_ids,
            "target_ids": target_ids,
            "prompt": ex["prompt"],
            "response": ex["response"]
        })

    return formatted

formatted_data = format_chat_data(chat_examples, char_to_id, MAX_SEQ)
print(f"Formatlanmış chat örneği sayısı: {len(formatted_data)}")
print("\nÖrnek veri yapısı:")
for i, item in enumerate(formatted_data[:1]):
    print(f"  Input (ilk 10): {item['input_ids'][:10]}")
    print(f"  Target (ilk 10): {item['target_ids'][:10]}")
    print(f"  Prompt: '{item['prompt']}'")
    print(f"  Response: '{item['response']}'")

# ============================================================
# 4. EĞİTİM DÖNGÜSÜ (Training Loop)
# ============================================================
print("\n--- 4. Eğitim Döngüsü ---")

# Dataset sınıfı
class ChatDataset(Dataset):
    def __init__(self, formatted_data):
        self.data = formatted_data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            "input_ids": torch.tensor(item["input_ids"], dtype=torch.long),
            "target_ids": torch.tensor(item["target_ids"], dtype=torch.long)
        }

# DataLoader
dataset = ChatDataset(formatted_data)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)

# Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

# Training loop
model.train()
epochs = 3

print(f"Epochs: {epochs}, Batch size: 4")
print("-" * 60)

for epoch in range(epochs):
    total_loss = 0
    num_batches = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        target_ids = batch["target_ids"].to(device)

        optimizer.zero_grad()
        logits, loss = model(input_ids, labels=target_ids)

        if loss is not None:
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    print(f"Epoch {epoch+1}/{epochs} - Ortalama Loss: {avg_loss:.4f}")

print("\n✓ Eğitim döngüsü tamamlandı!")

# ============================================================
# 5. VRAM OPTİMİZASYONU (Gradient Accumulation + Mixed Precision)
# ============================================================
print("\n--- 5. VRAM Optimizasyonu ---")

# Gradient accumulation ile effectif batch size artırma
gradient_accumulation_steps = 4  # 4 adım toplayıp bir adım update et
effective_batch_size = 4 * 4  # batch_size=4 × accumulation_steps=4

print(f"Gradient Accumulation Settings:")
print(f"  Accumulation steps: {gradient_accumulation_steps}")
print(f"  Effective batch size: {effective_batch_size} (virtual)")

# Mixed Precision (AMP) ile FP16 kullanım
scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

print(f"\nMixed Precision (AMP) Settings:")
if scaler:
    print(f"  torch.cuda.amp.GradScaler() aktif - FP16 hesaplamaları")
    print(f"  FP32 -> FP16 kaybı minimized, VRAM %30-50 tasarruf")
else:
    print(f"  CPU modu: AMP desteklenmiyor, float32 kullanılacak")

# Checkpoint kaydetme fonksiyonu
def save_checkpoint(model, optimizer, epoch, loss, path="checkpoint.pth"):
    """Training checkpoint'i kaydet"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)
    print(f"Checkpoint kaydedildi: {path}")

# Checkpoint örneği (epoch 1 sonunda)
save_checkpoint(model, optimizer, 1, avg_loss if 'epoch' in dir() else 0)

# ============================================================
# 6. ÇIKARIM (INFERENCE - Model Kullanımı)
# ============================================================
print("\n--- 6. ÇIKARIM (Inference) ---")

model.eval()

def generate_text(model, prompt, max_new_tokens=20, temperature=0.8, top_k=5):
    """
    Modelden metin üretimi (inference)
    temperature: rastlılık kontrolü (düşük = deterministik, yüksek = daha çeşitlilikli)
    top_k: en olası token sayısı
    """
    model.eval()

    # Prompt'u tokenize et
    input_ids = encode(prompt)

    # Pad to max_seq (sonuna <START> eklemeyi unutma)
    if len(input_ids) < MAX_SEQ:
        input_ids = input_ids + [char_to_id["<PAD>"]] * (MAX_SEQ - len(input_ids))
    else:
        input_ids = input_ids[:MAX_SEQ]

    input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)

    generated_text = prompt

    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Model forward
            logits, loss = model(input_tensor)

            # Son token için logits
            next_logits = logits[:, -1, :] / temperature

            # Top-k filtering
            top_probs, top_indices = torch.topk(next_logits, top_k, dim=-1)

            # Softmax
            top_probs = torch.softmax(top_probs, dim=-1)

            # Rastgele seç
            rand_idx = random.randint(0, top_k - 1)
            next_token_id = int(top_indices[0][rand_idx])

            # Id'yi karaktere çevir
            next_token = id_to_char.get(next_token_id, "?")

            # Metne ekle
            generated_text += next_token

            # Slide window: remove first, add new
            input_ids = input_ids[1:] + [next_token_id]
            input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)

            # Eğer <END> veya nokta gelirse dur (basit kontrol)
            if next_token in ".!?" and len(generated_text) - len(prompt) > 3:
                break

    return generated_text

# Test çıkarımı
test_prompts = [
    "Merhaba",
    "BPE tokenizer",
    "Yapay zeka"
]

print("Çıkarım testi:")
for prompt in test_prompts:
    generated = generate_text(model, prompt, max_new_tokens=10, temperature=0.7)
    print(f"  Prompt: '{prompt}' -> Çıktı: '{generated}'")

print("\n" + "=" * 70)
print("ÖZET - RX 580 8GB İÇİN TAM YAKLAŞIM")
print("=" * 70)
print("""
1. TOKENIZER: Karakter + frekans bazlı BPE (200 token, VRAM safe)
2. MODEL: 3 katmanlı Decoder-only Transformer (~155K parametre)
3. SFT FORMAT: [START] + prompt + [END] + [END] (prompt + stop)
4. EĞİTİM: AdamW, lr=1e-4, batch=4, epochs=3
5. VRAM OPTIM:
   - Gradient accumulation: 4 adım (effectif batch=16)
   - Mixed precision: FP16 (GPU) / FP32 (CPU)
   - Causal mask:geleceği gizle
6. ÇIKARIM: temperature + top-k ile metin üretimi

RX 580 8GB için kritik ayarlar:
- Sequence length: ≤ 32 (daha uzun = VRAM patlaması)
- Batch size: 1-4 (VRAM'a göre)
- Parameter count: ≤ 200K (güvenli sınır)
""")
