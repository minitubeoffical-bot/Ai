#!/usr/bin/env python
"""
Kütüphane kurulumu ve hızlı test skripti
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
print(f"CUPY available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

from tokenizers import Tokenizer

# Basit tokenizer test
tokenizer = Tokenizer()
print("✓ Tokenizer başarıyla yüklendi")

print("\n=== Tüm kontroller başarılı ===")