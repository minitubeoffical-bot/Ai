#!/usr/bin/env python
"""
Kütüphane kurulumu ve hızlı test skripti v3 - Encoding düzeltmesi
"""

import subprocess
import sys

def install(package):
    """Paketi pip ile kur"""
    print(f"Installing: {package}...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

print("=== Checking libraries ===")

# Gerekli kütüphaneler
required = [
    "torch",
    "tokenizers",
]

for pkg in required:
    try:
        __import__(pkg)
        print(f"✓ {pkg} already installed")
    except ImportError:
        install(pkg)

print("\n=== Testing Torch and Tokenizer ===")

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

print("✓ Tokenizer successfully created")

# Basit test
test_text = "Hello world"
tokens = tokenizer.encode(test_text)
print(f"  '{test_text}' -> {len(tokens.ids)} tokens")

print("\n=== All checks passed ===")