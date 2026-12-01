#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Türkçe Wikipedia API'sinden ücretsiz, anahtarsız eğitim verisi toplar.

ÖNEMLİ:
- Kaynak: Wikimedia Türkiye Wikipedia (https://tr.wikipedia.org)
- Lisans: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)
- Her soru/cevap çiftinde kaynak URL ve lisans saklanır.
- Hazır model, ücretli API veya API anahtarı kullanılmaz.

Kullanım:
    python build_wiki_corpus.py
"""

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://tr.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "YerelSohbetEgitim/1.0 (yerel egitim araci; contact: local@example.com)",
    "Accept-Language": "tr",
}
OUTPUT = Path(__file__).resolve().parent / "output" / "wiki_corpus.json"
MAX_ANSWER_CHARS = 260
DEFAULT_TARGET = 10000
SLEEP_BETWEEN = 0.1

CURATED_TITLES = [
    "Yapay zeka", "Python (programlama dili)", "Makine öğrenmesi", "Derin öğrenme",
    "Transformer (derin öğrenme modeli)", "Doğal dil işleme", "Algoritma",
    "Veri yapısı", "Veritabanı", "SQL", "HTML", "CSS", "JavaScript",
    "İşletim sistemi", "Linux", "Windows", "Android", "İnternet", "Web tarayıcısı",
    "Bilgisayar", "Mikroişlemci", "Bellek (bilgisayar)", "Yapay uydu", "Robot",
    "Türkiye", "İstanbul", "Ankara", "İzmir", "Bursa", "Antalya", "Kapadokya",
    "Efes", "Troya", "Göbeklitepe", "Osmanlı İmparatorluğu", "Türk Kurtuluş Savaşı",
    "Mustafa Kemal Atatürk", "Fatih Sultan Mehmet", "Mimar Sinan", "Cumhuriyet",
    "Dünya", "Güneş", "Ay", "Mars", "Venüs", "Jüpiter", "Yıldız", "Galaksi",
    "Evren", "Gökada", "Kara delik", "Uzay", "Roket", "Teleskop",
    "Okyanus", "Deniz", "Dağ", "Nehir", "Göl", "Orman", "Çöl", "Volkan",
    "Deprem", "Hava durumu", "İklim", "Atmosfer", "Rüzgâr", "Yağmur", "Kar",
    "İnsan", "Beyin", "DNA", "Gen", "Hücre", "Bakteri", "Virüs", "Aşı",
    "Kan", "Kalp", "Akciğer", "İskelet sistemi", "Sinir sistemi", "Hastalık",
    "Tıp", "Eczacılık", "Psikoloji", "Felsefe", "Din", "İslam", "Hristiyanlık",
    "Tarih", "Arkeoloji", "Edebiyat", "Türk edebiyatı", "Nâzım Hikmet",
    "Kitap", "Kütüphane", "Yazı", "Türkçe", "Alfabe", "Dilbilgisi",
    "Müzik", "Piyano", "Gitar", "Tiyatro", "Opera", "Dans", "Sinema",
    "Resim", "Heykel", "Mimari", "Fotoğrafçılık", "Sanat", "Moda",
    "Futbol", "Basketbol", "Voleybol", "Satranç", "Olimpiyat Oyunları", "Yüzme",
    "Fizik", "Kimya", "Biyoloji", "Matematik", "Geometri", "İstatistik",
    "Olasılık", "Elektrik", "Manyetizma", "Işık", "Ses", "Enerji",
    "Güneş enerjisi", "Rüzgâr enerjisi", "Nükleer enerji", "Fosil yakıt",
    "Ekonomi", "Para", "Banka", "Borsa", "Enflasyon", "İşsizlik", "Vergi",
    "Eğitim", "Üniversite", "Okul", "Öğretmen", "Hukuk", "Anayasa", "Mahkeme",
    "Polis", "Ordu", "Sağlık", "Hastane", "Doktor", "İlaç", "Eczane",
    "Tarım", "Hayvancılık", "Kahve", "Çay", "Çikolata", "Ekmek", "Pirinç",
    "Kedi", "Köpek", "Kuş", "Balık", "At", "Aslan", "Kartal", "Ağaç", "Çiçek",
    "Bitki", "Mantar", "Turizm", "Otel", "Havaalanı", "Metro", "Otobüs",
    "Tren", "Uçak", "Gemi", "Otomobil", "Trafik", "Posta", "Telefon",
    "E-posta", "Sosyal medya", "Video oyunu", "Roblox", "Minecraft",
]


def api_get(params):
    """Wikipedia API çağrısı (3 deneme, nazik gecikme)."""
    payload = dict(params)
    payload.update({"format": "json", "formatversion": "2", "maxlag": "5"})
    url = API + "?" + urllib.parse.urlencode(payload)
    request = urllib.request.Request(url, headers=HEADERS)
    last_error = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=25) as response:
                return json.load(response)
        except Exception as exc:
            last_error = exc
            time.sleep(1.0 + attempt * 1.5)
    raise last_error


def clean_extract(text):
    """Ansiklopedi metnini sohbet cevabına uygun hale getirir."""
    text = re.sub(r"==+\s*[^=]+\s*==+", " ", text)
    text = re.sub(r"[\[\]{}|<>\\]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chosen = []
    total = 0
    for sentence in sentences[:3]:
        if chosen and total + len(sentence) + 1 > MAX_ANSWER_CHARS:
            break
        chosen.append(sentence)
        total += len(sentence) + 1
    text = " ".join(chosen)
    if len(text) > MAX_ANSWER_CHARS:
        text = text[:MAX_ANSWER_CHARS].rsplit(" ", 1)[0].rstrip(" ,.;:") + "..."
    return text


def fetch_extract(title):
    data = api_get({
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "exintro": 1,
        "exsentences": 4,
        "exlimit": 1,
        "redirects": 1,
        "titles": title,
    })
    pages = data.get("query", {}).get("pages", [])
    if not pages:
        return None, None
    page = pages[0]
    extract = (page.get("extract") or "").strip()
    real_title = page.get("title", title)
    if len(extract) < 70:
        return None, None
    return real_title, clean_extract(extract)


def random_titles(limit=4000):
    """Birden fazla istekle rastgele başlık toplar (API istek başına en fazla 500)."""
    titles = []
    while len(titles) < limit:
        batch = min(500, limit - len(titles))
        try:
            data = api_get({
                "action": "query",
                "generator": "random",
                "grnnamespace": 0,
                "grnlimit": batch,
                "prop": "info",
            })
        except Exception as exc:
            print(f"  Rastgele başlık isteği başarısız: {exc}", flush=True)
            break
        found = [
            page["title"]
            for page in data.get("query", {}).get("pages", [])
            if page.get("title")
        ]
        if not found:
            break
        titles.extend(found)
        time.sleep(0.2)
    return list(dict.fromkeys(titles))


def main():
    parser = argparse.ArgumentParser(description="Türkçe Wikipedia eğitim verisi toplar.")
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET,
                        help=f"Hedef soru/cevap çifti sayısı (varsayılan: {DEFAULT_TARGET})")
    parser.add_argument("--append", action="store_true",
                        help="Mevcut korpusun üzerine ekle (tekrar toplamaz)")
    args = parser.parse_args()
    target = args.target

    entries = []
    seen = set()
    if args.append and OUTPUT.exists():
        try:
            entries = json.loads(OUTPUT.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            entries = []
        for item in entries:
            source = item.get("source", "")
            if source:
                seen.add(
                    urllib.parse.unquote(source.rsplit("/", 1)[-1]).replace("_", " ")
                )
        print(f"Mevcut korpus: {len(entries)} örnek", flush=True)

    titles = list(dict.fromkeys(CURATED_TITLES))
    # Başlık başına 3 soru üretilir; atlanan başlıklar için fazlasını topla.
    remaining = max(0, target - len(entries))
    needed_titles = max(200, (remaining // 3) + 500)
    print(f"Hedef: {target} örnek, ~{needed_titles} yeni başlık toplanıyor...",
          flush=True)
    try:
        titles.extend(random_titles(needed_titles))
    except Exception as exc:
        print(f"Rastgele başlık alınamadı, seçili konular kullanılacak: {exc}")
    titles = [title for title in dict.fromkeys(titles) if title not in seen]

    failed = 0

    for index, title in enumerate(titles, 1):
        if title in seen or len(entries) >= target:
            continue
        seen.add(title)
        try:
            real_title, answer = fetch_extract(title)
            if not answer:
                failed += 1
                continue
            source = "https://tr.wikipedia.org/wiki/" + urllib.parse.quote(
                real_title.replace(" ", "_"), safe="()_,."
            )
            full_answer = (
                answer
                if answer.lower().startswith(real_title.lower())
                else f"{real_title}: {answer}"
            )
            entries.append({
                "question": f"{real_title} nedir?",
                "answer": full_answer,
                "source": source,
                "license": "CC BY-SA 4.0",
            })
            entries.append({
                "question": f"{real_title} hakkında kısa bilgi ver.",
                "answer": full_answer,
                "source": source,
                "license": "CC BY-SA 4.0",
            })
            entries.append({
                "question": f"{real_title} hakkında ne biliyorsun?",
                "answer": full_answer,
                "source": source,
                "license": "CC BY-SA 4.0",
            })
            if index % 100 == 0:
                print(f"  {index}/{len(titles)} başlık, {len(entries)} örnek", flush=True)
        except Exception as exc:
            failed += 1
            print(f"  Atlandı: {title} ({exc})", flush=True)
        time.sleep(SLEEP_BETWEEN)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"\nKaydedildi: {OUTPUT}")
    print(f"Soru/cevap çifti: {len(entries)} (atlanan başlık: {failed})")
    print("Kaynak: Türkçe Wikipedia - CC BY-SA 4.0")


if __name__ == "__main__":
    main()
