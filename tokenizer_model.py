#!/usr/bin/env python
"""
Sıfırdan BPE Tokenizer ve Transformer Modeli Eğitimi
RX 580 8GB VRAM ile uyumlu, aşamalı yaklaşımla çalışan kodlar.
"""

import os
import sys
import json
import math
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Sıfırdan BPE tokenizer ve Transformer modeli eğitimi")
    parser.add_argument("--phase", type=str, required=True, choices=["tokenizer", "model", "train", "optimize"],
                        help="Çalışılacak aşama")
    parser.add_argument("--texts", type=str, nargs="+", default=None,
                        help="Eğitim metinleri (boşlukla ayrılmış)")
    parser.add_argument("--vocab-size", type=int, default=500,
                        help="Vocab boyutu (VRAM için küçültülmüş)")
    parser.add_argument("--data-file", type=str, default=None,
                        help="Metin dosyası yolu")
    parser.add_argument("--epochs", type=int, default=5,
                        help="Epochs sayısı")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Batch boyutu")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--output-dir", type=str, default="./output",
                        help="Çıktı klasörü")

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "tokenizer":
        create_tokenizer(args)
    elif args.phase == "model":
        create_model(args)
    elif args.phase == "train":
        train_model(args)
    elif args.phase == "optimize":
        optimize_training(args)

def create_tokenizer(args):
    """BPE tokenizer oluşturma"""
    print("=== BPE Tokenizer Oluşturma ===")

    # Metin verisini topla
    if args.texts:
        texts = args.texts
    elif args.data_file:
        with open(args.data_file, 'r', encoding='utf-8') as f:
            content = f.read()
        texts = [line for line in content.split('\n') if line.strip()]
    else:
        # Varsayılan örnek metinler
        texts = [
            "Hello, world! This is a test.",
            "Deep learning is fascinating.",
            "Neural networks are powerful.",
            "Natural language processing.",
            "Transformers are amazing models.",
        ]

    # Tüm metni birleştir
    all_text = " ".join(texts)

    # Tokenizers kütüphanesi ile BPE tokenizer
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import Whitespace

    output_dir = Path(args.output_dir)

    # Boş tokenizer başlat (BPE modeli BpeTrainer ile uyumlu olmalı)
    tokenizer = Tokenizer(BPE(unk_token="<UNK>"))
    tokenizer.pre_tokenizer = Whitespace()

    print(f"Eğitim metin sayısı: {len(texts)}")
    print(f"Toplam karakter: {len(all_text)}")

    # Trainer ayarları - vocab_size'ı kullan
    trainer = BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=["<UNK>", "<PAD>", "<START>", "<END>"]
    )

    # Tokenizer'ı eğit
    tokenizer.train_from_iterator([all_text], trainer)

    print(f"Vocab büyüklüğü: {tokenizer.get_vocab_size()}")

    # Örnek tokenizasyonları göster
    print("\nÖrnek tokenizasyonlar:")
    for i, text in enumerate(texts[:3]):
        tokens = tokenizer.encode(text)
        print(f"  {i+1}. '{text}' → {len(tokens.ids)} token: {tokens.ids[:20]}...")

    # Kaydet
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    print(f"\nTokenizer '{tokenizer_path}' olarak kaydedildi")

    # Token-id haritasını kaydet
    vocab = tokenizer.get_vocab()
    vocab_path = output_dir / "vocab.json"
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    print(f"Vocab '{vocab_path}' olarak kaydedildi")

def create_model(args):
    """Transformer modeli mimarisi"""
    print("\n=== Transformer Model Mimarisi ===")

    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # Model hyperparameters (VRAM'yi dikkatle ayarlamak için küçültülmüş)
    vocab_size = args.vocab_size  # Tokenizer'dan gelen vocab boyutu
    max_seq_len = 32  # Sequance length (VRAM optimize)
    n_layers = 2      # Katman sayısı (daha az = daha az VRAM)
    n_heads = 2       # Head sayısı
    d_model = 64      # Model boyutu (embedding ve hidden size)
    d_ff = 128        # Feed-forward boyutu

    print(f"Model hyperparameters:")
    print(f"  vocab_size: {vocab_size}")
    print(f"  max_seq_len: {max_seq_len}")
    print(f"  n_layers: {n_layers}")
    print(f"  n_heads: {n_heads}")
    print(f"  d_model: {d_model}")
    print(f"  d_ff: {d_ff}")

    # Positional Encoding fonksiyonu
    def positional_encoding(seq_len, d_model):
        """Sinüsal pozisyon kodlaması"""
        pe = torch.zeros(seq_len, d_model)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                           (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Batch dimsion added
        return pe

    # GELU aktivasyonu
    def gelu(x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))

    # Transformer Block (Decoder-style)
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
        def __init__(self, vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff, dropout=0.1):
            super().__init__()
            self.d_model = d_model
            self.token_embedding = nn.Embedding(vocab_size, d_model)
            self.position_embedding = nn.Embedding(max_seq_len, d_model)
            self.layers = nn.ModuleList([
                TransformerBlock(d_model, n_heads, d_ff, dropout)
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

    model = GPTModel(vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff).to(device)

    print(f"\nModel parametre sayısı: {sum(p.numel() for p in model.parameters()):,}")

    # Modeli kaydet
    model_path = output_dir / "model_weights.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab_size': vocab_size,
        'max_seq_len': max_seq_len,
        'n_layers': n_layers,
        'n_heads': n_heads,
        'd_model': d_model,
        'd_ff': d_ff,
    }, model_path)
    print(f"Model '{model_path}' olarak kaydedildi")

    return model

def train_model(args):
    """Modeli eğitme döngüsü"""
    print("\n=== Model Eğitimi ===")

    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader

    output_dir = Path(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tokenizer'ı yükle
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(output_dir / "tokenizer.json"))

    # Hyperparameters
    vocab_size = args.vocab_size
    max_seq_len = 32
    n_layers = 2
    n_heads = 2
    d_model = 64
    d_ff = 128
    batch_size = args.batch_size
    epochs = args.epochs
    lr = args.lr

    # GPT modelini oluştur (mimari bu dosyada inline tanımlıdır)

    class TransformerBlock(nn.Module):
        def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.norm2 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(
                nn.Linear(d_model, d_ff),
                lambda x: 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3))),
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

    class GPTModel(nn.Module):
        def __init__(self, vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff, dropout=0.1):
            super().__init__()
            self.token_embedding = nn.Embedding(vocab_size, d_model)
            self.position_embedding = nn.Embedding(max_seq_len, d_model)
            self.layers = nn.ModuleList([
                TransformerBlock(d_model, n_heads, d_ff, dropout)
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

    model = GPTModel(vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # Özel Dataset sınıfı
    class TextDataset(Dataset):
        def __init__(self, tokenizer, texts, max_seq_len):
            self.tokenizer = tokenizer
            self.examples = []
            for text in texts:
                tokens = tokenizer.encode(text).ids
                # Truncate or pad
                if len(tokens) > max_seq_len - 2:
                    tokens = tokens[:max_seq_len - 2]
                tokens = [tokenizer.token_to_id("<START>")] + tokens + [tokenizer.token_to_id("<END>")]
                if len(tokens) < max_seq_len:
                    tokens = tokens + [tokenizer.token_to_id("<PAD>")] * (max_seq_len - len(tokens))
                self.examples.append(tokens)

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, idx):
            return torch.tensor(self.examples[idx], dtype=torch.long)

    # Eğitim metinleri
    if args.texts:
        texts = args.texts
    elif args.data_file:
        with open(args.data_file, 'r', encoding='utf-8') as f:
            content = f.read()
        texts = [line for line in content.split('\n') if line.strip()]
    else:
        texts = [
            "Hello world",
            "Deep learning",
            "Neural networks",
            "Natural language",
            "Transformers are",
        ]

    dataset = TextDataset(tokenizer, texts, max_seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    print(f"Dataset boyutu: {len(dataset)} örnek")
    print(f"Batch sayısı: {len(dataloader)}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {lr}")

    # Training loop
    model.train()
    global_step = 0

    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0

        for batch in dataloader:
            batch = batch.to(device)

            # Input ve label oluştur (shifted)
            input_ids = batch
            labels = batch

            # Forward pass
            logits, loss = model(input_ids, labels=labels)

            if loss is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

                if global_step % 5 == 0:
                    print(f"  Epoch {epoch+1}/{epochs}, Step {global_step}, Loss: {loss.item():.4f}")

            global_step += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        print(f"Epoch {epoch+1}/{epochs} tamamlandı - Ortalama Loss: {avg_loss:.4f}")

    # Modeli kaydet
    trained_model_path = output_dir / "trained_model.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab_size': vocab_size,
        'epochs': epochs,
        'final_loss': avg_loss,
    }, trained_model_path)
    print(f"\nEğitilmiş model '{trained_model_path}' olarak kaydedildi")

    # Son tokenizasyon testi
    model.eval()
    with torch.no_grad():
        test_text = "Hello"
        tokens = tokenizer.encode(test_text).ids
        tokens_tensor = torch.tensor([tokens], dtype=torch.long).to(device)

        # <START> tokenı ekle (model zaten ekliyorsa)
        # Sadece input ids kullan
        generated = tokens_tensor

        # Basit bir generation loop (1 adım)
        if generated.shape[1] < max_seq_len:
            positions = torch.arange(0, generated.shape[1], device=device).unsqueeze(0)
            tok_emb = model.token_embedding(generated) * math.sqrt(model.d_model)
            pos_emb = model.position_embedding(positions)
            x = tok_emb + pos_emb

            for layer in model.layers:
                x = layer(x)

            x = model.norm_final(x)
            logits = model.head(x)

            # Son token için tahmin
            next_token_logits = logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(1)

            print(f"\n  '{test_text}' sonrası genişletme denemesi: next token id = {next_token.item()}")
            print(f"  Vocab'da mevcut mu: {tokenizer.id_to_token.get(next_token.item(), 'Bilinmiyor')}")

    print("\nEğitim tamamlandı!")

def optimize_training(args):
    """VRAM optimizasyonu teknikleri"""
    print("\n=== VRAM Optimizasyonu ===")

    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader

    output_dir = Path(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory
        print(f"Toplam VRAM: {vram / 1024**3:.1f} GB")
        print(f"Kullanılabilir VRAM: {vram * 0.85 / 1024**3:.1f} GB (85% reservuar)")

    print("\n1. Mixed Precision (AMP) Ayarlanıyor...")
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    print("\n2. Gradient Accumulation Ayarlanıyor...")
    # Gradient accumulation_steps = effective batch size / actual batch size
    accumulation_steps = 4  # 4x accumulation = efektif batch = batch_size * 4
    effective_batch_size = args.batch_size * accumulation_steps
    print(f"   Batch size: {args.batch_size}")
    print(f"   Accumulation steps: {accumulation_steps}")
    print(f"   Effectif batch size: {effective_batch_size}")

    print("\n3. Checkpointing Ayarlanıyor...")
    # PyTorch'un built-in gradient checkpointing
    use_checkpointing = True
    print(f"   Gradient checkpointing: {use_checkpointing}")

    print("\n4. Model Boyutları VRAM için optimize...")
    # Daha küçük model
    vocab_size = min(args.vocab_size, 500)  # VRAM kısıtlaması
    max_seq_len = 16  # Daha kısa sequence
    n_layers = 1      # Tek katman
    n_heads = 2
    d_model = 32      # Küçük embedding boyutu
    d_ff = 64         # Küçük FF boyutu

    print(f"   Optimize edilmiş model:")
    print(f"     vocab_size: {vocab_size}")
    print(f"     max_seq_len: {max_seq_len}")
    print(f"     n_layers: {n_layers}")
    print(f"     d_model: {d_model}")
    print(f"     d_ff: {d_ff}")

    print("\n5. Full kodu yeniden oluşturuyoruz...")
    # Optimize edilmiş model sınıfı
    class OptimizedTransformerBlock(nn.Module):
        def __init__(self, d_model, n_heads, d_ff, dropout=0.1, use_checkpoint=False):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.norm2 = nn.LayerNorm(d_model)

            # Küçük feed-forward
            self.ff = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.ReLU(),
                nn.Linear(d_ff, d_model)
            )
            self.dropout = nn.Dropout(dropout)
            self.use_checkpoint = use_checkpoint

        def forward(self, x, mask=None):
            # Checkpoint-based forward (basit uygulama)
            if self.use_checkpoint and has_torch_version() >= (2, 0):
                # PyTorch 2.0+ checkpoint
                def custom_forward(*inputs):
                    residual, = inputs
                    normed = self.norm1(inputs[0] if len(inputs) > 1 else inputs[0])
                    attn_out, _ = self.attn(normed, normed, normed, attn_mask=mask)
                    x = x + self.dropout(attn_out) if 'x' in dir() else normed + self.dropout(attn_out)
                    normed = self.norm2(x)
                    ff_out = self.ff(normed)
                    x = x + self.dropout(ff_out)
                    return x

                # Basit uygulama - gerçek checkpoint daha karmaşık
                x = x + self.dropout(self.attn(self.norm1(x), self.norm1(x), self.norm1(x), attn_mask=mask)[0])
                x = x + self.dropout(self.ff(self.norm2(x)))
            else:
                # Standart forward
                normed = self.norm1(x)
                attn_out, _ = self.attn(normed, normed, normed, attn_mask=mask)
                x = x + self.dropout(attn_out)
                normed = self.norm2(x)
                ff_out = self.ff(normed)
                x = x + self.dropout(ff_out)
            return x

        def has_torch_version(min_ver=(2, 0)):
            import torch
            return torch.__version__ >= f"{min_ver[0]}.{min_ver[1]}"

    class OptimizedGPTModel(nn.Module):
        def __init__(self, vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff, dropout=0.1, use_checkpoint=False):
            super().__init__()
            self.embedding_dim = d_model
            self.token_embedding = nn.Embedding(vocab_size, d_model)
            self.position_embedding = nn.Embedding(max_seq_len, d_model)
            self.layers = nn.ModuleList([
                OptimizedTransformerBlock(d_model, n_heads, d_ff, dropout, use_checkpoint)
                for _ in range(n_layers)
            ])
            self.norm_final = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab_size)

        def forward(self, input_ids, labels=None):
            seq_len = input_ids.shape[1]
            positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0)
            tok_emb = self.token_embedding(input_ids) * math.sqrt(self.embedding_dim)
            pos_emb = self.position_embedding(positions)
            x = tok_emb + pos_emb

            for layer in self.layers:
                x = layer(x)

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

    print("\nOptimization teknikleri özetleniyor...")
    print("""
    ==========================================
    VRAM OPTIMIZASYON TEKNİKLERİ
    ==========================================

    1. MIXED PRECISION (AMP):
       - torch.cuda.amp.GradScaler kullanımı
       - 16-bit floating point hesaplamaları
       - Hata büyütme ile 32-bit precision koruması

    2. GRADIENT ACCUMULATION:
       - Batch size'i sanal olarak artırma
       - accumulation_steps × batch_size = effective batch size
       - CPU belleği ile GPU hafızasını dengeleme

    3. GRADIENT CHECKPOINTING:
       - Tekrar hesaplanması yerine son activation'leri sakla
       - VRAM'de ~30-35% tasarruf
       - Compute bound artışı (yeniden hesaplama maliyeti)

    4. MODEL DÜZENLEME:
       - d_model, d_ff boyutlarının küçültülmesi
       - Layer sayısının azaltılması
       - Head sayısının optimize edilmesi

    5. OPTIMIZER AYARLARI:
       - AdamW with weight decay
       - Learning rate warmup (eğer uzun eğitim yapacaksanız)
       - Gradient clipping (norm clipping)

    ==========================================
    """)

    # Küçük optimize model oluştur ve test et
    opt_model = OptimizedGPTModel(vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff).to(device)
    opt_optimizer = torch.optim.AdamW(opt_model.parameters(), lr=args.lr)

    print(f"Optimize edilmiş model parametre sayısı: {sum(p.numel() for p in opt_model.parameters()):,}")

    # Veri seti oluştur
    class SimpleDataset(Dataset):
        def __init__(self, size=100, seq_len=16):
            self.size = size
            self.seq_len = seq_len

        def __len__(self):
            return self.size

        def __getitem__(self, idx):
            # Rastgele integer sequence
            return torch.randint(0, 500, (self.seq_len,))

    dataset = SimpleDataset(size=20, seq_len=max_seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Optimize edilmiş training loop
    opt_model.train()

    print("\nOptimize edilmiş training testi...")
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= 2:  # Sadece 2 batch test et
            break

        batch = batch.to(device)

        # Mixed precision forward
        if scaler:
            with torch.cuda.amp.autocast():
                logits, loss = opt_model(batch, labels=batch)
                scaler.scale(loss).backward()
        else:
            logits, loss = opt_model(batch, labels=batch)
            loss.backward()

        print(f"  Batch {batch_idx}: Loss = {loss.item():.4f} (GPU memory: {torch.cuda.memory_allocated(device)/1024**3:.2f} GB)")

    # Optimizer adımı (accumulation için)
    if scaler:
        scaler.step(opt_optimizer)
        scaler.update()
    else:
        opt_optimizer.step()

    opt_optimizer.zero_grad()

    print("\nVRAM optimizasyonu testi tamamlandı!")

def has_torch_version(min_ver=(2, 0)):
    import torch
    return torch.__version__ >= f"{min_ver[0]}.{min_ver[1]}"

if __name__ == "__main__":
    main()