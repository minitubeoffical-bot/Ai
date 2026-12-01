#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Yerel AI asistanını tek bir Windows .exe dosyasına paketler.

Çıktı:
    dist/YerelAI.exe

İçine dahil edilir:
    app.py + sohbet motoru + eğitilmiş model + tüm korpuslar + arayüz

Kullanım:
    python build_exe.py

Not: İlk çalıştırmada onefile exe kendini geçici klasöre açar; 10-20 sn sürebilir.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED = [
    ROOT / "app.py",
    ROOT / "templates" / "chat.html",
    ROOT / "output" / "local_chat_model.pt",
    ROOT / "output" / "wiki_corpus.json",
    ROOT / "output" / "site_corpus.json",
]


def main():
    missing = [str(path) for path in REQUIRED if not path.exists()]
    if missing:
        print("Eksik dosyalar:")
        for path in missing:
            print("  " + path)
        return 1

    command = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name", "YerelAI",
        "--add-data", f"{ROOT / 'templates' / 'chat.html'};templates",
        "--add-data", f"{ROOT / 'output' / 'local_chat_model.pt'};output",
        "--add-data", f"{ROOT / 'output' / 'wiki_corpus.json'};output",
        "--add-data", f"{ROOT / 'output' / 'site_corpus.json'};output",
        "--hidden-import", "flask",
        "--hidden-import", "jinja2",
        "--hidden-import", "markupsafe",
        "--collect-all", "torch",
        str(ROOT / "app.py"),
    ]

    print("Paketleniyor: dist/YerelAI.exe")
    print("Bu işlem torch boyutu nedeniyle birkaç dakika sürebilir.", flush=True)

    # Düşük RAM'li makinelerde OpenBLAS/OMP çoklu thread analiz sırasında
    # bellek tüketebiliyor; tek thread ile derle daha güvenli.
    env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    result = subprocess.run(command, cwd=ROOT, env=env)
    if result.returncode != 0:
        print(f"Paketleme başarısız (kod {result.returncode})")
        return result.returncode

    exe = ROOT / "dist" / "YerelAI.exe"
    print(f"\nTamamlandı: {exe}")
    print(f"Boyut: {exe.stat().st_size / 1024 / 1024:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
