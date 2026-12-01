#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Matematik eğitim verisi üretir: binlerce "adım adım düşünerek çözüm" örneği.

Her örnek:
    question : Türkçe matematik sorusu
    answer   : "Düşünüyorum: 1) ... 2) ... Sonuç: X" biçiminde çözüm
    source   : "yerel üretim (matematik eğitim seti)"

Çözümler math_solver.py tarafından deterministik olarak üretilir; böylece
modelin çalışma zamanındaki cevapları ile eğitim verisi birebir tutarlıdır.

Kullanım:
    python build_math_corpus.py --count 8000
"""

import argparse
import json
import random
from pathlib import Path

from math_solver import format_reasoning, solve

OUTPUT = Path(__file__).resolve().parent / "output" / "math_corpus.json"
SOURCE = "yerel üretim (matematik eğitim seti)"


# ---------------------------------------------------------------------------
# Soru üreticileri: her biri (soru, tür) döndürür
# ---------------------------------------------------------------------------

def gen_add(rng):
    a, b = rng.randint(2, 999), rng.randint(2, 999)
    return rng.choice([
        f"{a} + {b} kaç?",
        f"{a} ile {b} toplandığında kaç olur?",
        f"{a} ve {b} sayılarının toplamı kaç?",
        f"{a} artı {b} kaç eder?",
    ])


def gen_sub(rng):
    a = rng.randint(20, 999)
    b = rng.randint(2, a)
    return rng.choice([
        f"{a} - {b} kaç?",
        f"{a}'den {b} çıkarılırsa kaç kalır?",
        f"{a} eksi {b} kaçtır?",
    ])


def gen_mul(rng):
    a, b = rng.randint(2, 60), rng.randint(2, 60)
    return rng.choice([
        f"{a} × {b} kaç?",
        f"{a} * {b} kaç?",
        f"{a} ile {b} çarpılırsa kaç olur?",
        f"{a} sayısını {b} ile çarp kaç?",
    ])


def gen_div(rng):
    b = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20])
    q = rng.randint(2, 25)
    a = b * q
    return rng.choice([
        f"{a} / {b} kaç?",
        f"{a} ÷ {b} kaç?",
        f"{a} sayısı {b} eşit parçaya bölünürse her biri kaç?",
    ])


def gen_percent(rng):
    base = rng.choice([120, 150, 180, 200, 240, 250, 300, 360, 400, 450,
                       500, 600, 750, 800, 1000, 1200, 1500, 2000])
    pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75])
    return rng.choice([
        f"{base}'ın %{pct}'i kaç?",
        f"{base} sayısının yüzde {pct}'i kaç eder?",
        f"{base} üzerinden yüzde {pct} hesapla kaç?",
    ])


def gen_percent_change(rng):
    base = rng.randint(100, 5000)
    pct = rng.choice([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 75, 80])
    if rng.random() < 0.5:
        return rng.choice([
            f"{base} TL'ye yüzde {pct} zam eklendiğinde kaç TL olur?",
            f"{base} sayısı yüzde {pct} artırılırsa kaç olur?",
            f"Fiyat {base} TL iken yüzde {pct} artış sonrası kaç TL olur?",
            f"{base} üzerine yüzde {pct} eklendiğinde yeni değer kaç?",
        ])
    return rng.choice([
        f"{base} TL'lik üründe yüzde {pct} indirim olursa kaç TL kalır?",
        f"{base} sayısı yüzde {pct} azaltılırsa kaç olur?",
        f"{base} TL'lik ürüne yüzde {pct} indirim uygulanınca ödeme kaç TL?",
        f"{base} değerinden yüzde {pct} düşülürse kaç kalır?",
    ])


def gen_average(rng):
    n = rng.randint(3, 5)
    nums = [rng.randint(10, 100) for _ in range(n)]
    joined = ", ".join(str(x) for x in nums)
    return rng.choice([
        f"{joined} sayılarının ortalaması kaç?",
        f"{joined} değerlerinin aritmetik ortalaması nedir?",
        f"{joined} sayılarının ortalama değeri kaçtır?",
    ])


def gen_equation(rng):
    coef = rng.randint(2, 12)
    const = rng.randint(1, 30)
    x = rng.randint(1, 20)
    right = coef * x + const
    return rng.choice([
        f"{coef}x + {const} = {right} ise x kaç?",
        f"{coef}x + {const} = {right} denkleminde x kaç?",
        f"x + {const} = {const + x} ise x kaç?",
    ])


def gen_sum_diff(rng):
    small = rng.randint(5, 40)
    big = small + rng.randint(2, 30)
    total = small + big
    diff = big - small
    return rng.choice([
        f"Toplamı {total}, farkı {diff} olan iki sayıdan büyüğü kaç?",
        f"Toplamı {total}, farkı {diff} olan iki sayıdan küçüğü kaç?",
    ])


def gen_rect(rng):
    a, b = rng.randint(3, 40), rng.randint(3, 40)
    return rng.choice([
        f"{a} ve {b} dikdörtgenin alanı kaç?",
        f"{a} cm ve {b} cm kenarlı dikdörtgenin çevresi kaç?",
    ])


def gen_square(rng):
    a = rng.randint(2, 400)
    return rng.choice([
        f"Bir kenarı {a} olan karenin alanı kaç?",
        f"Karenin bir kenarı {a} ise çevresi kaç?",
        f"{a} birimlik karenin alanı nedir?",
        f"Kenar uzunluğu {a} olan karede çevre kaç?",
    ])


def gen_triangle(rng):
    base, height = rng.randint(4, 120), rng.randint(3, 100)
    return rng.choice([
        f"Tabanı {base}, yüksekliği {height} olan üçgenin alanı kaç?",
        f"{base} ve {height} değerleriyle üçgen alanı kaç?",
        f"Üçgenin tabanı {base}, yüksekliği {height} ise alanı nedir?",
    ])


def gen_circle(rng):
    r = rng.randint(2, 200)
    return rng.choice([
        f"Yarıçapı {r} olan dairenin alanı kaç?",
        f"Yarıçapı {r} olan dairenin çevresi kaç?",
        f"{r} birim yarıçaplı dairenin alanı nedir?",
    ])


def gen_speed(rng):
    speed = rng.choice([30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140])
    hours = rng.randint(2, 24)
    if rng.random() < 0.5:
        return rng.choice([
            f"{speed} km/sa hızla {hours} saat kaç km yol alınır?",
            f"{speed} km/sa hızla {hours} saatte ne kadar yol gidilir?",
            f"Bir araba saatte {speed} km hızla giderse {hours} saatte kaç km yol alır?",
        ])
    distance = speed * hours
    return rng.choice([
        f"{distance} km yolu {speed} km/sa hızla kaç saatte alırız?",
        f"{distance} km'lik yol {speed} km/sa ile kaç saat sürer?",
        f"Hız {speed} km/sa iken {distance} km kaç saatte gidilir?",
    ])


def gen_discount(rng):
    price = rng.randint(50, 5000)
    pct = rng.choice([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 75])
    return rng.choice([
        f"{price} TL'lik ürün yüzde {pct} indirimle kaç TL olur?",
        f"{price} TL'ye yüzde {pct} eklendiğinde kaç TL olur?",
        f"{price} TL'lik bilete yüzde {pct} indirim uygulandıktan sonra ödeme kaç TL?",
        f"Fiyatı {price} TL olan ürüne yüzde {pct} zam gelirse yeni fiyat kaç TL?",
    ])


def gen_sequence(rng):
    start = rng.randint(1, 15)
    count = rng.randint(20, 120)
    end = start + count - 1
    return rng.choice([
        f"{start}'den {end}'e kadar sayıların toplamı kaç?",
        f"{start} ile {end} arasındaki sayıların toplamı nedir?",
    ])


def gen_minmax(rng):
    n = rng.randint(3, 7)
    nums = rng.sample(range(1, 5000), n)
    joined = ", ".join(str(x) for x in nums)
    return rng.choice([
        f"{joined} sayılarının en büyüğü kaç?",
        f"{joined} değerlerinden en küçüğü kaç?",
        f"{joined} arasındaki en büyük sayı kaç?",
    ])


def gen_proportion(rng):
    people = rng.randint(2, 18)
    days = rng.randint(2, 40)
    target = rng.randint(2, 20)
    work = rng.choice(["bir işi", "boya işini", "kitap okuma işini",
                       "tarla ekimini"])
    return (f"{people} kişi {days} günde {work} bitiriyor, "
            f"{target} kişi kaç günde bitirir?")


def gen_units(rng):
    value = rng.randint(2, 5000)
    return rng.choice([
        f"{value} kilometre kaç metredir?",
        f"{value} kilogram kaç gramdır?",
        f"{value} litre kaç mililitre?",
        f"{value} saat kaç dakikadır?",
        f"{value} dakika kaç saniyedir?",
        f"{value} metre kaç santimetredir?",
        f"{value} gram kaç miligramdır?",
    ])


def gen_power(rng):
    base = rng.randint(2, 30)
    exp = rng.randint(2, 5)
    number = rng.choice([16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 196,
                         225, 256, 289, 324, 361, 400, 441, 484, 529, 576,
                         625, 676, 729, 784, 841, 900, 961, 1024, 1089, 1156])
    divisor = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 11, 13])
    dividend = rng.randint(20, 999)
    return rng.choice([
        f"{base} üslü {exp} kaç?",
        f"{number} sayısının karekökü kaç?",
        f"{dividend} sayısının {divisor} ile bölümünden kalan kaç?",
        f"{base} sayısının {exp}. kuvveti kaç?",
    ])


def gen_age(rng):
    age = rng.randint(8, 40)
    years = rng.randint(2, 25)
    return f"{age} yaşındayım, {years} yıl sonra kaç yaşındayım?"


GENERATORS = [
    (gen_add, 700),
    (gen_sub, 600),
    (gen_mul, 600),
    (gen_div, 600),
    (gen_percent, 700),
    (gen_percent_change, 500),
    (gen_average, 600),
    (gen_equation, 700),
    (gen_sum_diff, 400),
    (gen_rect, 500),
    (gen_square, 400),
    (gen_triangle, 400),
    (gen_circle, 400),
    (gen_speed, 500),
    (gen_discount, 500),
    (gen_sequence, 500),
    (gen_minmax, 400),
    (gen_proportion, 400),
    (gen_units, 400),
    (gen_power, 400),
    (gen_age, 300),
]


def main():
    parser = argparse.ArgumentParser(description="Matematik eğitim verisi üretir.")
    parser.add_argument("--count", type=int, default=8000,
                        help="Üretilecek örnek sayısı (varsayılan: 8000)")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    entries = []
    seen = set()
    skipped = 0

    for generator, weight in GENERATORS:
        target = max(1, round(args.count * weight / sum(w for _g, w in GENERATORS)))
        produced = 0
        attempts = 0
        while produced < target and attempts < target * 12:
            attempts += 1
            question = generator(rng)
            if question in seen:
                continue
            result = solve(question)
            if not result:
                skipped += 1
                continue
            answer = format_reasoning(result["steps"], result["final"])
            seen.add(question)
            entries.append({
                "question": question,
                "answer": answer,
                "source": SOURCE,
                "license": "CC0 (yerel üretim)",
                "kind": result["kind"],
            })
            produced += 1
        print(f"  {generator.__name__}: {produced} örnek", flush=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"\nKaydedildi: {OUTPUT}")
    print(f"Toplam örnek: {len(entries)} (çözülemeyen: {skipped})")
    print("Biçim: 'Düşünüyorum: ... Sonuç: X' (adım adım akıl yürütme)")


if __name__ == "__main__":
    main()
