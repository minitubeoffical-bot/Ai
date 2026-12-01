#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Sohbet sisteminin uçtan uca testi (Flask test client ile).

Kullanım:
    python test_chat.py
"""

import json
import re

from app import app

TEST_MESSAGES = [
    "Merhaba",
    "Naber?",
    "10 + 90 kaç?",
    "Bana Python ile hesap makinesi yap.",
    "Az önce sana ne sordum?",
    "Sence Roblox için nasıl bir oyun yapmalıyım?",
    "Bilmiyorum.",
    "Bugün nasılsın?",
    "Bana bir hikâye anlat.",
    "Yapay zekâ nasıl çalışır?",
    "sa",
    "dsa",
    "Yapay zeka nedir?",
    "Piyano nedir?",
    "Atatürk kimdir?",
    "Dünya kaç yaşında?",
    "kanka",
    "alo",
    "Kuantum teleportasyonu nedir?",
    "2x + 3 = 11 ise x kaç?",
    "240'ın %25'i kaç?",
    "3, 7, 11 sayılarının ortalaması kaç?",
    "80 km/sa hızla 3 saat kaç km yol alınır?",
    "500 TL'lik ürün %20 indirim kaç TL?",
]

# Matematik soruları ve beklenen doğru sonuçlar
MATH_CASES = [
    ("10 + 90 kaç?", "100"),
    ("2x + 3 = 11 ise x kaç?", "4"),
    ("240'ın %25'i kaç?", "60"),
    ("3, 7, 11 sayılarının ortalaması kaç?", "7"),
    ("80 km/sa hızla 3 saat kaç km yol alınır?", "240"),
    ("500 TL'lik ürün %20 indirim kaç TL?", "400"),
    ("1'den 100'e kadar sayıların toplamı kaç?", "5050"),
]

YASAKLI = ["Anladım:", "Karakter tahmini", "daha fazla bağlam sağlayabilirsiniz"]


def main():
    client = app.test_client()
    client.post("/api/reset", json={})

    responses = []
    failures = []

    print("=" * 72)
    print(f"{len(TEST_MESSAGES)} MESAJLIK SOHBET TESTİ")
    print("=" * 72)

    for i, message in enumerate(TEST_MESSAGES, 1):
        resp = client.post("/api/chat", json={"message": message})
        data = resp.get_json()
        text = data.get("response", "") if isinstance(data, dict) else ""

        responses.append(text)
        problems = []
        if not text or len(text) < 4:
            problems.append("boş/çok kısa cevap")
        for banned in YASAKLI:
            if banned.lower() in text.lower():
                problems.append(f"yasaklı kalıp: {banned}")
        if text and text == message:
            problems.append("kullanıcı mesajını sadece tekrar ediyor")
        if text and i > 1 and text == responses[i - 2]:
            problems.append("önceki cevapla aynı")
        code_or_math = (
            "```" in text or bool(re.search(r"\d+\s*[+\-*/=]\s*\d+", text))
        )
        if (
            text
            and not code_or_math
            and sum(ch in "{}[]@|%&#^~`+=<>" for ch in text) >= 2
        ):
            problems.append("rastgele sembol üretildi")
        if text and len(re.findall(r"[A-ZÇĞİÖŞÜ]{3,}", text[1:])) >= 3:
            problems.append("bozuk büyük harf yığını")

        status = "OK" if not problems else "HATA: " + ", ".join(problems)
        if problems:
            failures.append((message, problems))

        print(f"\n{i:02d}. Kullanıcı: {message}")
        print(f"    Model ({data.get('model', '?')}): {text}")
        print(f"    Durum: {status}")

    # Ek kontroller
    print("\n" + "-" * 72)
    print("MATEMATİK DOĞRULUK TESTİ")
    for question, expected in MATH_CASES:
        data = client.post("/api/chat", json={"message": question}).get_json()
        text = data.get("response", "")
        reasoning = data.get("reasoning") or ""
        ok = expected in text
        if not ok:
            failures.append((question, [f"yanlış sonuç: {expected} bekleniyordu"]))
        if "Düşünüyorum" not in reasoning:
            failures.append((question, ["düşünme adımları yok"]))
        print(f"  {question} -> {text} | {'OK' if ok else 'HATA'}")

    print("\n" + "-" * 72)
    info = client.get("/api/model_info").get_json()
    print(f"Model bilgisi: {json.dumps(info, ensure_ascii=False)}")

    bos = client.post("/api/chat", json={"message": "   "})
    print(f"Boş mesaj kontrolü: HTTP {bos.status_code}, {bos.get_json()}")

    reset = client.post("/api/reset", json={}).get_json()
    print(f"Sıfırlama: {reset}")

    tekrar = client.post("/api/chat", json={"message": "Merhaba"}).get_json()
    print(f"Sıfırlama sonrası 'Merhaba': {tekrar.get('response')}")

    tekrar2 = client.post("/api/chat", json={"message": "Merhaba"}).get_json()
    print(f"Aynı soru ikinci kez: {tekrar2.get('response')}")
    if tekrar2.get("response") == tekrar.get("response"):
        failures.append(("çeşitlilik", ["aynı soruya aynı cevap tekrar geldi"]))

    farkli = len(set(responses))
    print(f"\nFarklı cevap sayısı: {farkli}/{len(TEST_MESSAGES)}")
    if farkli < len(TEST_MESSAGES) - 2:
        failures.append(("çeşitlilik", [f"sadece {farkli} farklı cevap"]))

    print("=" * 72)
    if failures:
        print(f"TEST BAŞARISIZ ({len(failures)} sorun)")
        return 1
    print("TEST BAŞARILI: tüm mesajlar doğal ve bağlama uygun cevap üretti.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
