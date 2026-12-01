#!/usr/bin/env python
"""
Kütüphane kurulumu ve hızlı test skripti v4 - emoji yerine plain text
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
        print(f"{pkg} already installed")
    except ImportError:
        install(pkg)

print("\n=== Testing Torch and Tokenizer ===")

import torch
print(f"Torch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

from tokenizers import Tokenizer
from tokenizers.pre_tokenizers import Whitespace

# Doğru kullanım: Tokenizer(model) - WordLevel modeli
from tokenizers.models import WordLevel
tokenizer = Tokenizer(WordLevel(vocab={}, unk_token="<UNK>"))
tokenizer.pre_tokenizer = Whitespace()

print("Tokenizer successfully created")

# Basit test
test_text = "Hello world"
tokens = tokenizer.encode(test_text)
print(f"  'Hello world' -> {len(tokens.ids)} tokens")

print("\n=== All checks passed ===")