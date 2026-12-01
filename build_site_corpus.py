#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Wikimedia ailesindeki ücretsiz sitelerden Türkçe eğitim verisi toplar.

Kaynaklar:
  * tr.wikipedia.org   - Türkçe Wikipedia
  * tr.wiktionary.org  - Vikisözlük (kelime anlamları)
  * tr.wikiquote.org   - Vikisöz (kişi/alıntı sayfaları)
  * tr.wikivoyage.org  - Vikigezgin (seyahat rehberleri)
  * tr.wikibooks.org   - Vikikitap (ders kitapları)

API anahtarı, ücretli servis veya hazır model kullanılmaz.
Metinler Wikimedia lisanslarıyla (CC BY-SA) gelir; her örnekte kaynak URL'si saklanır.

Kullanım:
    python build_site_corpus.py
"""

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

HEADERS = {
    "User-Agent": "YerelSohbetEgitim/1.0 (yerel egitim araci; contact: local@example.com)",
    "Accept-Language": "tr",
}
OUTPUT = Path(__file__).resolve().parent / "output" / "site_corpus.json"
MAX_CHARS = 260

SITES = {
    "wikipedia": ("tr.wikipedia.org", "Türkçe Wikipedia", "CC BY-SA 4.0"),
    "wiktionary": ("tr.wiktionary.org", "Vikisözlük", "CC BY-SA 3.0"),
    "wikiquote": ("tr.wikiquote.org", "Vikisöz", "CC BY-SA 4.0"),
    "wikivoyage": ("tr.wikivoyage.org", "Vikigezgin", "CC BY-SA 4.0"),
    "wikibooks": ("tr.wikibooks.org", "Vikikitap", "CC BY-SA 4.0"),
}

WORDS = [
    "kedi", "köpek", "su", "ateş", "toprak", "hava", "güneş", "ay", "yıldız",
    "deniz", "dağ", "nehir", "göl", "orman", "ağaç", "çiçek", "bitki", "tohum",
    "insan", "çocuk", "anne", "baba", "arkadaş", "dost", "aile", "ev", "kapı",
    "pencere", "masa", "sandalye", "kitap", "defter", "kalem", "okul", "öğretmen",
    "öğrenci", "bilgi", "bilim", "sanat", "müzik", "resim", "kitaplık", "kütüphane",
    "yazılım", "donanım", "bilgisayar", "program", "veri", "ağ", "internet",
    "matematik", "sayı", "toplam", "çarpma", "bölme", "oran", "yüzde", "ölçü",
    "hız", "kuvvet", "enerji", "ısı", "sıcaklık", "soğuk", "ışık", "renk", "ses",
    "koku", "tat", "dokunma", "zaman", "saat", "gün", "ay", "yıl", "mevsim",
    "ilkbahar", "yaz", "sonbahar", "kış", "yağmur", "kar", "rüzgâr", "bulut",
    "yemek", "ekmek", "çay", "kahve", "süt", "bal", "şeker", "tuz", "meyve",
    "sebze", "et", "balık", "tavuk", "yumurta", "un", "hamur", "çorba", "tatlı",
    "sağlık", "hastalık", "ilaç", "doktor", "hastane", "kan", "kalp", "beyin",
    "göz", "kulak", "el", "ayak", "baş", "yüz", "saç", "diş", "cilt", "kemik",
    "giysi", "ayakkabı", "şapka", "pantolon", "gömlek", "elbise", "çanta",
    "şehir", "köy", "kasaba", "ülke", "harita", "yol", "köprü", "bina", "ev",
    "tren", "uçak", "araba", "gemi", "otobüs", "bisiklet", "yolculuk", "seyahat",
    "oyun", "oynak", "top", "futbol", "basketbol", "satranç", "yarış", " Takım",
    "hikâye", "şiir", "roman", "masal", "kahraman", "serüven", "gizem", "sonuç",
    "kelime", "cümle", "harf", "alfabe", "dil", "konuşma", "yazı", "okuma",
    "anlam", "kavram", "fikir", "düşünce", "hayal", "gerçek", "doğru", "yanlış",
    "güzel", "çirkin", "büyük", "küçük", "uzun", "kısa", "hızlı", "yavaş",
]
WORDS = [w.strip() for w in WORDS]


def api(host, params):
    payload = dict(params)
    payload.update({"format": "json", "formatversion": 2, "maxlag": 5})
    url = f"https://{host}/w/api.php?" + urllib.parse.urlencode(payload)
    request = urllib.request.Request(url, headers=HEADERS)
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.load(response)
        except Exception as exc:
            last = exc
            time.sleep(1.0 + attempt)
    raise last


def clean_text(text):
    text = re.sub(r"==+\s*[^=]+\s*==+", " ", text)
    text = re.sub(r"\{\{[^{}]*\}\}", " ", text)
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"[\[\]{}|<>\\']+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chosen, total = [], 0
    for sentence in sentences[:2]:
        if chosen and total + len(sentence) + 1 > MAX_CHARS:
            break
        chosen.append(sentence)
        total += len(sentence) + 1
    result = " ".join(chosen)
    if len(result) > MAX_CHARS:
        result = result[:MAX_CHARS].rsplit(" ", 1)[0].rstrip(" ,.;:") + "..."
    return result


def fetch_extract(host, title):
    data = api(host, {
        "action": "query", "prop": "extracts", "explaintext": 1,
        "exintro": 1, "exsentences": 3, "exlimit": 1, "redirects": 1,
        "titles": title,
    })
    pages = data.get("query", {}).get("pages", [])
    if not pages:
        return None, None
    extract = clean_text(pages[0].get("extract") or "")
    if len(extract) < 60:
        return None, None
    return pages[0].get("title", title), extract


def random_titles(host, limit):
    data = api(host, {
        "action": "query", "generator": "random", "grnnamespace": 0,
        "grnlimit": limit, "prop": "info",
    })
    return [
        page["title"]
        for page in data.get("query", {}).get("pages", [])
        if page.get("title")
    ]


def wiktionary_definition(word):
    data = api("tr.wiktionary.org", {
        "action": "parse", "page": word, "prop": "wikitext",
    })
    wikitext = data.get("parse", {}).get("wikitext", "")
    section = re.search(
        r"===\s*(Ad|Sıfat|Eylem|Zamir|Sayı|Ön ad|Ünlem|Bağlaç)\s*===\s*\n"
        r"(.*?)(?=\n===|\Z)",
        wikitext,
        re.S,
    )
    if not section:
        return None
    line = re.search(r"^#\s+(.+)$", section.group(2), re.M)
    if not line:
        return None
    definition = line.group(1)
    for _ in range(3):
        definition = re.sub(r"\{\{[^{}]*\}\}", " ", definition)
    definition = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", definition)
    definition = re.sub(r"'{2,}", "", definition)
    definition = re.sub(r"\s+", " ", definition).strip(" .,:;")
    if len(definition) < 25 or len(definition) > 300:
        return None
    return definition[:MAX_CHARS].rsplit(" ", 1)[0] + "."


def add_entry(entries, site_key, title, question, answer):
    host, site_name, license_name = SITES[site_key]
    source = "https://" + host + "/wiki/" + urllib.parse.quote(
        title.replace(" ", "_"), safe="()_,."
    )
    entries.append({
        "question": question,
        "answer": answer,
        "source": source,
        "site": site_name,
        "license": license_name,
    })


def collect_extracts(entries, site_key, titles, question_builder):
    for title in titles:
        try:
            real_title, extract = fetch_extract(SITES[site_key][0], title)
            if not extract:
                continue
            for question in question_builder(real_title):
                add_entry(entries, site_key, real_title, question, extract)
        except Exception as exc:
            print(f"  Atlandı [{site_key}] {title}: {exc}", flush=True)
        time.sleep(0.15)


def main():
    entries = []

    print("Vikisözlük: kelime anlamları...", flush=True)
    for word in dict.fromkeys(WORDS):
        try:
            definition = wiktionary_definition(word)
            if definition:
                answer = f"{word}: {definition}"
                add_entry(entries, "wiktionary", word, f"{word} ne demek?", answer)
                add_entry(entries, "wiktionary", word, f"{word} anlamı nedir?", answer)
        except Exception as exc:
            print(f"  Atlandı [wiktionary] {word}: {exc}", flush=True)
        time.sleep(0.15)
    print(f"  {len(entries)} örnek", flush=True)

    print("Vikisöz: kişi ve alıntı sayfaları...", flush=True)
    before = len(entries)
    try:
        titles = random_titles(SITES["wikiquote"][0], 120)
    except Exception as exc:
        titles = []
        print(f"  Başlık alınamadı: {exc}", flush=True)
    collect_extracts(
        entries, "wikiquote", titles,
        lambda t: [f"{t} kimdir?", f"{t} hakkında Vikisöz'de ne var?"],
    )
    print(f"  {len(entries) - before} örnek", flush=True)

    print("Vikigezgin: seyahat rehberleri...", flush=True)
    before = len(entries)
    travel_titles = [
        "İstanbul", "Türkiye", "Ankara", "İzmir", "Antalya", "Paris",
        "Londra", "Tokyo", "Roma", "Mısır",
    ]
    try:
        travel_titles += random_titles(SITES["wikivoyage"][0], 120)
    except Exception as exc:
        print(f"  Başlık alınamadı: {exc}", flush=True)
    collect_extracts(
        entries, "wikivoyage", dict.fromkeys(travel_titles),
        lambda t: [
            f"{t} hakkında seyahat bilgisi ver.",
            f"{t} gezilecek yerler",
        ],
    )
    print(f"  {len(entries) - before} örnek", flush=True)

    print("Vikikitap: ders kitapları...", flush=True)
    before = len(entries)
    try:
        book_titles = random_titles(SITES["wikibooks"][0], 100)
    except Exception as exc:
        book_titles = []
        print(f"  Başlık alınamadı: {exc}", flush=True)
    collect_extracts(
        entries, "wikibooks", book_titles,
        lambda t: [f"{t} kitabı ne anlatıyor?"],
    )
    print(f"  {len(entries) - before} örnek", flush=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"\nKaydedildi: {OUTPUT}")
    print(f"Toplam örnek: {len(entries)}")
    print("Kaynaklar: Wikipedia, Vikisözlük, Vikisöz, Vikigezgin, Vikikitap")


if __name__ == "__main__":
    main()
