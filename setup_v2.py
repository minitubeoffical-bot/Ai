#!/usr/bin/env python
"""
Kütüphane kurulumu ve hızlı test skripti v2 - Tokenizer düzeltmesi
"""

import subprocess
import sys

def install(package):
    """Paketi pip ile kur"""
    print(f"Kuruluyor: {package}...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

print("=== Kütüphaneler Kontrol Ediliyor ===")

# Gerekli kütüphaneler
required = [
    "torch",
    "tokenizers",
]

for pkg in required:
    try:
        __import__(pkg)
        print(f"✓ {pkg} zaten yüklü")
    except ImportError:
        install(pkg)

print("\n=== Test: Basit Torch ve Tokenizer çalıştırma ===")

import torch
print(f"Torch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

from tokenizers import Tokenizer

# Doğru kullanım: Tokenizer(model) - WordLevel modeli
from tokenizers.models import WordLevel
tokenizer = Tokenizer(WordLevel(vocab={}, unk_token="<UNK>"))
tokenizer.pre_tokenizer = Tokenizer.pre_tokenizers.Whitespace()

print("✓ Tokenizer başarıyla oluşturuldu")

# Basit test
test_text = "Hello world"
tokens = tokenizer.encode(test_text)
print(f"  '{test_text}' → {len(tokens.ids)} tokenlar")

print("\n=== Tüm kontroller başarılı ===")