#!/usr/bin/env python
"""
Sıfırdan Basit BPE Tokenizer Demo
RX 580 8GB VRAM ile uyumlu
"""

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

# Vocab oluştur (karakterler + özel tokenler)
vocab = {}
for i, c in enumerate("abcdefghijklmnopqrstuvwxyz0123456789,.;! "):
    vocab[c] = i
vocab["<UNK>"] = 26
vocab["<PAD>"] = 27
vocab["<START>"] = 28
vocab["<END>"] = 29

print(f"Vocab size: {len(vocab)}")

# Tokenizer oluştur
tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<UNK>"))
tokenizer.pre_tokenizer = Whitespace()

# Test metinler
test_texts = ["hello world", "deep learning", "neural networks"]
print("\nMetinler ve tokenizasyonları:")
for text in test_texts:
    tokens = tokenizer.encode(text)
    print(f"  '{text}' -> {len(tokens.ids)} token: {tokens.ids[:15]}...")
    # Decode geri dön
    decoded = tokenizer.decode(tokens.ids)
    print(f"    Decoded: '{decoded}'")

print("\nTokenizer demo başarılı!")