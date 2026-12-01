#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Sıfırdan eğitilecek yerel sohbet modeli için Türkçe diyalog korpusu.

Yerel diyaloglar + build_wiki_corpus.py ile toplanan Türkçe Wikipedia
soru/cevapları birlikte kullanılır. Hazır model veya API anahtarı yoktur.

Kullanım:
    from chat_corpus import BASE_DIALOGUES, build_augmented_dialogues
"""

import json
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# Temel soru / cevap çiftleri
# ---------------------------------------------------------------------------

BASE_DIALOGUES = [
    # --- Selamlama ve küçük sohbet -----------------------------------------
    ("merhaba", "Merhaba! Size nasıl yardımcı olabilirim?"),
    ("Merhaba", "Merhaba! Bugün neler yapmak istersiniz?"),
    ("selam", "Selam! Nasıl gidiyor?"),
    ("Selamun aleyküm", "Aleyküm selam! Nasılsınız?"),
    ("naber", "İyidir, teşekkürler! Sen nasılsın?"),
    ("Naber?", "İyiyim dostum, sen naber?"),
    ("naber dostum", "İyi dostum, sen nasılsın? Ne yapıyorsun?"),
    ("nasılsın", "Ben iyiyim, teşekkür ederim. Sen nasılsın?"),
    ("Bugün nasılsın?", "Bugün gayet iyiyim, enerjim yerinde. Sen nasılsın?"),
    ("iyidir sen", "İyi olduğunu duyduğuma sevindim! Size nasıl yardımcı olabilirim?"),
    ("teşekkürler", "Rica ederim! Başka bir şey lazımsa buradayım."),
    ("Teşekkür ederim", "Ne demek! İstediğin zaman yazabilirsin."),
    ("sağ ol", "Ne demek! Yardımcı olduysam ne mutlu."),
    ("görüşürüz", "Görüşürüz! Kendine iyi bak."),
    ("İyi geceler", "İyi geceler! Güzel rüyalar."),
    ("Günaydın", "Günaydın! Güzel bir gün olsun."),
    ("sa", "Selam! Nasılsın? Size nasıl yardımcı olabilirim?"),
    ("slm", "Selam! Nasıl gidiyor?"),
    ("nbr", "İyiyim, teşekkürler. Sen nasılsın?"),
    ("alo", "Alo! Selam, ben buradayım. Sorunu söyle."),
    ("Alo", "Alo! Evet, dinliyorum. Ne oldu?"),
    ("kanka", "Selam kanka! Nasılsın, ne yapıyorsun?"),
    ("knk", "Selam knk! Bir şey mi lazım?"),
    ("kanka naber", "İyi kanka, sen nasılsın? Ne var ne yok?"),
    ("naber knk", "İyi knk, sen nasıl gidiyorsun?"),
    ("selam kanka", "Selam kanka! Ne var ne yok?"),
    ("dostum", "Selam dostum! Ne yapıyorsun?"),
    ("reis", "Selam reis! Yardımcı olayım, ne lazım?"),
    ("kardeş", "Selam kardeş! Nasıl gidiyor?"),
    ("arkadaşım olur musun", "Olur mu? Elbette kanka, seninle sohbet etmek hoşuma gidiyor."),
    ("arkadaş olur musun", "Tabii ki olurum kanka, dostluk bedava."),
    ("benim arkadaşın misin", "Evet kanka, seninle sohbet etmeyi seviyorum."),
    ("seni seviyorum", "Ben de seni seviyorum kanka. Dostluğa devam."),
    ("ne yapıyorsun", "Seninle sohbet ediyorum kanka. Sen ne yapıyorsun?"),
    ("napıyorsun", "Seninle konuşuyorum kanka, sen nasılsın?"),
    ("seni çok seviyorum", "Ben de seni çok seviyorum kanka. Ne konuşmak istersin?"),
    ("mutsuzum", "Üzüldüğine üzüldüm kanka. Anlat istersen, dinliyorum."),
    ("kızgınım", "Anlıyorum kanka. Sinirini boşaltmak istersen konuş, dinliyorum."),
    ("yorgunum", "Yorgunluğunu anlıyorum kanka. Biraz dinlen, ben buradayım."),
    ("stresliyim", "Stresli görünüyorsun kanka. Konuşmak istersen seni dinlerim."),
    ("mahallem", "Mahallem, selam! Senden bahsetmek güzel."),
    ("seni çok özledim", "Ben de seni özledim kanka, hoş geldin."),
    ("naparsın", "İyiyim kanka, seninle sohbet ediyorum. Sen napiyorsun?"),
    ("işte bunu", "Hmm, ne demek istediğini tam anlamadım. Biraz daha açar mısın?"),
    ("anlat bakalım", "Tabii, anlat kanka. Seni dinliyorum."),
    ("dsa", "Bu ifadeyi anlayamadım. Ne demek istediğini bir cümleyle yazabilir misin?"),
    ("asdf", "Bu ifadeyi anlayamadım. Biraz daha açık yazabilir misin?"),
    ("adın ne", "Adım yerel AI asistanı. Türkçe konuşarak çalışıyorum."),
    ("kimsin", "Ben sıfırdan eğitilmiş, yerel çalışan bir yapay zeka asistanıyım."),
    ("kaç yaşındasın", "Yaşım yok; bir yazılımım. Ama sorularınıza yardımcı olabilirim."),
    ("Dünya kaç yaşında?", "Dünya yaklaşık 4,54 milyar yıl önce oluştu.",
     {"source": "https://tr.wikipedia.org/wiki/D%C3%BCnya", "license": "CC BY-SA 4.0"}),
    ("Evren kaç yaşında?", "Evren'in yaşı yaklaşık 13,8 milyar yıl olarak tahmin edilir.",
     {"source": "https://tr.wikipedia.org/wiki/Evren", "license": "CC BY-SA 4.0"}),
    ("Türkçe konuşur musun", "Evet, Türkçe konuşuyorum. Sorunuzu yazın lütfen."),
    ("ücretsiz misin", "Evet, tamamen ücretsiz ve yerel çalışıyorum. API anahtarı gerekmiyor."),
    ("api key gerekiyor mu", "Hayır, hiçbir API anahtarına ihtiyaç yok. Her şey bu bilgisayarda çalışır."),
    ("internete bağlanıyor musun", "Genelde yerel eğitim verimle cevap veririm; bulamazsam ücretsiz Wikipedia API'sinden bakarım. API anahtarı gerekmez."),
    ("bana kısa cevap ver", "Tamam, kısa konuşacağım."),
    ("biraz daha açıklar mısın", "Tabii, istersen konuyu adım adım anlatırım."),
    ("anlamadım", "Soruyu biraz farklı ifade edebilir misin? Yardımcı olmaya çalışayım."),
    ("Bilmiyorum.", "Sorun değil! Birlikte düşünebiliriz. Ne hakkında konuşmak istersin?"),
    ("Emin değilim", "Sorun yok, belirsizlik doğal. Elimden geldiğince yardımcı olurum."),
    ("Affedersin", "Önemi yok, devam edelim."),
    ("Bir sorunum var", "Anlat bakalım, sorun ne? Birlikte çözelim."),
    ("Bana bir soru sor", "Tamam: Sence iyi bir yazılımcıyı iyi yapan üç özellik nedir?"),
    ("Devam et", "Devam ediyorum. Başka bir örnek ister misin?"),

    # --- Matematik ----------------------------------------------------------
    ("10 + 90 kaç?", "10 + 90 = 100."),
    ("2 + 2 kaç?", "2 + 2 = 4."),
    ("15 çarpı 3 kaç?", "15 × 3 = 45."),
    ("100 bölü 4 kaç?", "100 ÷ 4 = 25."),
    ("50 - 18 kaç?", "50 - 18 = 32."),
    ("Toplama işlemi nasıl yapılır?", "Toplama, iki veya daha fazla sayıyı birleştirir. Örneğin 3 + 4 = 7 olur."),
    ("Çıkarma işlemi nasıl yapılır?", "Çıkarma, bir sayıdan diğerini eksiltir. Örneğin 9 - 5 = 4 olur."),
    ("Çarpma işlemi nasıl yapılır?", "Çarpma, tekrarlanan toplamadır. 4 × 3, dört tane üçün toplamıdır: 12."),
    ("Bölme işlemi nasıl yapılır?", "Bölme, bir sayıyı eşit parçalara ayırır. 12 ÷ 3 = 4 olur."),
    ("Ortalama nasıl hesaplanır?", "Tüm sayıları toplayıp kaç sayı varsa ona bölersiniz. Örneğin 2, 4 ve 6'nın ortalaması 4'tür."),
    ("Yüzde nasıl hesaplanır?", "Yüzde, parçanın bütüne oranının yüze katıdır. 200'ün yüzde 20'si 40'tır."),
    ("Faktöriyel nedir?", "Faktöriyel, 1'den o sayıya kadar olan tamsayıların çarpımıdır. 5! = 120."),
    ("Kare kök nedir?", "Kare kök, karesi verilen sayıyı veren değerdir. 9'un kare kökü 3'tür."),
    ("Üs nedir?", "Üs, bir sayının kaç kez kendisiyle çarpılacağını gösterir. 2³ = 8."),
    ("Matematik sorularını çözebilir misin?", "Evet, dört işlem ve temel matematik sorularını çözebilirim. Sorunuzu yazın."),

    # --- Kod ve Python ------------------------------------------------------
    ("Bana Python ile hesap makinesi yap.",
     "Tabii! Minimal bir hesap makinesi:\n"
     "```python\n"
     "def hesapla(a, b, islem):\n"
     "    if islem == '+': return a + b\n"
     "    if islem == '-': return a - b\n"
     "    if islem == '*': return a * b\n"
     "    if islem == '/': return a / b if b != 0 else 'Sıfıra bölme!'\n"
     "    return 'Geçersiz işlem'\n\n"
     "print(hesapla(10, 90, '+'))  # 100\n"
     "```\n"
     "İstersen kullanıcıdan girdi alan sürümünü de eklerim."),
    ("Python'da fonksiyon nasıl yazılır?",
     "`def` anahtar kelimesiyle yazılır:\n"
     "```python\n"
     "def topla(a, b):\n"
     "    return a + b\n"
     "```\n"
     "Sonra `topla(3, 4)` diyerek çağırırsın."),
    ("Python'da list comprehension nedir?",
     "Liste oluşturmanın kısa yoludur. Örnek: `[x*2 for x in range(5)]` "
     "çıktısı `[0, 2, 4, 6, 8]` olur."),
    ("Python'da try except nasıl kullanılır?",
     "Hataları yakalamak için kullanılır:\n"
     "```python\n"
     "try:\n"
     "    deger = int('abc')\n"
     "except ValueError:\n"
     "    deger = 0\n"
     "```\n"
     "Böylece program çökmez."),
    ("Python'da dosya nasıl okunur?",
     "`with open('veri.txt', encoding='utf-8') as f:` yazıp "
     "`icerik = f.read()` ile okuyabilirsin. `with` dosyayı otomatik kapatır."),
    ("Python'da sınıf nasıl tanımlanır?",
     "```python\n"
     "class Kedi:\n"
     "    def __init__(self, ad):\n"
     "        self.ad = ad\n"
     "    def ses(self):\n"
     "        return 'miyav'\n"
     "```\n"
     "`self`, nesnenin kendisini temsil eder."),
    ("Python'da f-string nedir?",
     "String içinde değişken kullanmanın kolay yoludur: "
     "`ad = 'Ali'; print(f'Merhaba {ad}')` çıktısı `Merhaba Ali` olur."),
    ("Python'da dictionary nasıl kullanılır?",
     "Anahtar-değer çiftleri tutar: `d = {'ad': 'Ali', 'yas': 25}`. "
     "`d['ad']` ile değere ulaşırsın."),
    ("Python'da döngü nasıl yazılır?",
     "`for i in range(3): print(i)` çıktısı 0, 1, 2 olur. "
     "`while` döngüsü ise koşul doğru olduğu sürece devam eder."),
    ("Python'da type hint nedir?",
     "Fonksiyonun beklediği tipleri belgeler: "
     "`def topla(a: int, b: int) -> int:`. Çalışmayı zorunlu kılmaz, okunabilirliği artırır."),
    ("Python'da pip nedir?",
     "Python paket yöneticisidir. `pip install flask` ile kütüphane kurarsın."),
    ("Python'da modül nedir?",
     "`.py` uzantılı dosyalardır. `import math` ile başka bir dosyadaki kodu kullanabilirsin."),
    ("Python'da lambda nedir?",
     "Adsız, tek satırlık fonksiyondur. Örnek: `kare = lambda x: x * x`."),
    ("Python'da sorted nasıl kullanılır?",
     "`sorted([3, 1, 2])` çıktısı `[1, 2, 3]` olur. "
     "`reverse=True` ile büyükten küçüğe sıralarsın."),
    ("Python'da regex nasıl kullanılır?",
     "`import re` ile `re.findall(r'\\d+', 'a123b')` kullanarak metindeki sayıları bulabilirsin."),
    ("Python'da JSON nasıl okunur?",
     "`import json` ile `json.loads('{\"a\": 1}')` yaparak sözlüğe çevirirsin. "
     "Dosya için `json.load(f)` kullanılır."),
    ("Python'da rastgele sayı nasıl üretilir?",
     "`import random; random.randint(1, 10)` ile 1 ile 10 arasında tamsayı üretirsin."),
    ("Python'da decorator nedir?",
     "Bir fonksiyonu sarıp davranışını değiştiren yapıdır. "
     "`@staticmethod` veya `@app.route` buna örnektir."),
    ("Python'da generator nedir?",
     "`yield` kullanan, değerleri tek tek üreten fonksiyondur. "
     "Bellek tasarrufu sağlar."),
    ("Python ile web sitesi nasıl yapılır?",
     "Flask ile basit bir sunucu kurabilirsin:\n"
     "```python\n"
     "from flask import Flask\n"
     "app = Flask(__name__)\n\n"
     "@app.route('/')\n"
     "def ana():\n"
     "    return 'Merhaba'\n"
     "```\n"
     "`app.run()` ile başlatırsın."),
    ("Flask nedir?",
     "Flask, Python için hafif bir web framework'üdür. "
     "API ve küçük web uygulamaları yazmak için idealdir."),
    ("Lua nedir?",
     "Lua, hafif bir betik dilidir. Roblox oyunlarında script yazmak için kullanılır."),
    ("Roblox'ta script nasıl yazılır?",
     "Roblox Studio'da bir Part ekleyip içine Script koyarsın. "
     "Örnek: `script.Parent.Touched:Connect(function() print('değdi') end)`."),
    ("Kodunu açıklar mısın?",
     "Tabii. Kodun ne yaptığını adım adım anlatayım; hangi kısmı merak ediyorsun?"),

    # --- Yapay zekâ ve model mimarisi --------------------------------------
    ("Yapay zekâ nasıl çalışır?",
     "Yapay zekâ, veriden örüntü öğrenip yeni durumlara karar veren sistemlerdir. "
     "Özellikle dil modelleri, metindeki bir kelimenin ardından hangi kelimenin geleceğini "
     "tahmin ederek çalışır. Çok sayıda örnek üzerinde eğitilen model, bu tahminleri "
     "birleştirerek cümleler üretir."),
    ("Yapay zeka nedir?",
     "Yapay zeka, insan zekasının belirli görevlerini taklit eden bilgisayar sistemleridir. "
     "Örnekleri arasında görüntü tanıma, dil çevirisi ve sohbet asistanları vardır."),
    ("Makine öğrenmesi nedir?",
     "Makine öğrenmesi, kuralları elle yazmak yerine veriden öğrenme yöntemidir. "
     "Model örnekleri görür, hatalarını düzeltir ve giderek daha iyi tahmin yapar."),
    ("Derin öğrenme nedir?",
     "Derin öğrenme, çok katmanlı sinir ağları kullanan makine öğrenmesidir. "
     "Katmanlar soyut özellikleri kademeli olarak öğrenir."),
    ("Transformer nedir?",
     "Transformer, self-attention mekanizması kullanan bir sinir ağı mimarisidir. "
     "Metindeki her token diğer tokenlarla ilişkilendirilebildiği için bağlamı iyi yakalar."),
    ("Self-attention nasıl çalışır?",
     "Her token, diğer tokenlara bir dikkat ağırlığı atar. "
     "Böylece model, bir kelimeyi anlarken cümlenin ilgili kısımlarına odaklanır."),
    ("Tokenizer nedir?",
     "Tokenizer, metni modelin anlayacağı sayısal tokenlara böler. "
     "Karakter bazlı tokenizer her harfi bir sayıya çevirir."),
    ("BPE nedir?",
     "BPE (Byte-Pair Encoding), sık geçen karakter çiftlerini birleştirerek "
     "kelime parçacıkları oluşturan bir tokenizasyon yöntemidir."),
    ("GPT nedir?",
     "GPT (Generative Pre-trained Transformer), metin üretmek için eğitilmiş "
     "decoder-only transformer modelidir. Sıradaki tokenı tahmin ederek yazar."),
    ("LLM nedir?",
     "LLM (Large Language Model), çok büyük metin verisiyle eğitilmiş dil modelidir. "
     "Soru cevaplama, çeviri ve kod yazma gibi görevleri yapabilir."),
    ("Model eğitimi nasıl yapılır?",
     "Veri hazırlanır, tokenlara çevrilir, model tahmin yapar. "
     "Tahmin ile gerçek arasındaki fark (loss) hesaplanıp ağırlıklar güncellenir. "
     "Bu işlem binlerce kez tekrarlanır."),
    ("Loss nedir?",
     "Loss, modelin tahmininin gerçekten ne kadar uzak olduğunu gösteren saydır. "
     "Eğitimde amaç bu değeri düşürmektir."),
    ("Gradient descent nedir?",
     "Loss'u azaltmak için ağırlıkları küçük adımlarla güncelleme yöntemidir. "
     "AdamW bu yöntemin yaygın bir varyantıdır."),
    ("Learning rate nedir?",
     "Öğrenme oranı, her adımda ağırlıkların ne kadar değiştirileceğini belirler. "
     "Çok büyük olursa eğitim kararsız, çok küçük olursa yavaş olur."),
    ("Overfitting nedir?",
     "Model eğitim verisini ezberleyip yeni veride kötü performans göstermesidir. "
     "Daha fazla veri, dropout ve erken durdurma ile azaltılabilir."),
    ("Epoch nedir?",
     "Epoch, tüm eğitim verisinin bir kez modelden geçmesidir. "
     "Genelde birden fazla epoch boyunca eğitim yapılır."),
    ("Batch size nedir?",
     "Batch size, bir eğitim adımında kaç örneğin işlendiğidir. "
     "Küçük batch daha az bellek kullanır."),
    ("Prompt mühendisliği nedir?",
     "Modelden istediğimiz cevabı almak için soruyu ve talimatları iyi biçimlendirme sanatıdır. "
     "Rol, bağlam ve çıktı formatı belirtmek işe yarar."),
    ("Fine-tuning nedir?",
     "Hazır eğitilmiş bir modeli belirli bir görev için daha fazla veriyle eğitmektir. "
     "Bizim modelimiz ise tamamen sıfırdan eğitilir."),
    ("Sıfırdan dil modeli yapılabilir mi?",
     "Evet. Yeterli veri, uygun tokenizer ve transformer mimarisiyle küçük bir dil modeli "
     "sıfırdan eğitilebilir. Bizim projemiz tam olarak bunu yapar."),
    ("VRAM neden önemli?",
     "VRAM, GPU'nun model ağırlıklarını ve ara hesaplamaları tuttuğu bellektir. "
     "Model büyüdükçe daha fazla VRAM gerekir."),
    ("CPU ile model eğitilebilir mi?",
     "Evet, ama GPU'dan çok daha yavaştır. Küçük modeller CPU'da da eğitilebilir."),
    ("Üretken AI nedir?",
     "Üretken AI, metin, görsel veya kod gibi yeni içerik üreten yapay zekâ sistemleridir."),
    ("Halüsinasyon nedir?",
     "Modelin bilmediği bir şeyi kendinden emin şekilde uydurmasıdır. "
     "Bu yüzden emin olmadığım konularda bilgi vermemeye çalışırım."),
    ("Sohbet geçmişi model için neden önemli?",
     "Geçmiş mesajlar modelin konuyu ve zamirleri anlamasını sağlar. "
     "'Az önce ne sordum?' gibi sorular ancak geçmişle cevaplanabilir."),

    # --- Roblox --------------------------------------------------------------
    ("Sence Roblox için nasıl bir oyun yapmalıyım?",
     "Önce küçük bir 'obby' ile başlamanı öneririm; çünkü tek oyunculu, kurulumu kolay "
     "ve öğrenme eğrisi düşük. Sonra engine ekleyip platformları hareketli hale getir. "
     "İkinci adımdaarkadaşlarınla yarış modu ekleyebilir, en iyi süreyi kaydedebilirsin. "
     "Grafikleri sade tut, haritayı 6-8 bölüme böl, her bölüme farklı bir mekanik koy. "
     "Böylece oyun hem yapılabilir hem de oynanış olarak çeşitli olur."),
    ("Roblox oyun fikri ver",
     "Küçük bir kasaba simülasyonu düşün: oyuncu sabah işe gidiyor, para kazanıyor, "
     "dükkân açıyor ve kasabayı geliştiriyor. İlk sürümde sadece üç iş ve iki dükkân yeterli."),
    ("Roblox'ta obby nasıl yapılır?",
     "Part'ları basamak gibi diz, her birine `Touched` event'i bağla. "
     "Oyuncu bölümü bitirdiğinde checkpoint'i güncelle. İlk sürümde 10 platform yeterli."),
    ("Roblox'ta simülasyon oyunu nasıl yapılır?",
     "Önce bir kaynak tanımla, örneğin ağaç. Oyuncu ağacı kesince envantere odun ekle. "
     "Sonra odunu satıp para kazan ve daha iyi alet al. Döngü böyle kurulur."),
    ("Roblox'ta yarış oyunu nasıl yapılır?",
     "Bir start bölgesi, kontrol noktaları ve finish bölgesi oluştur. "
     "Her checkpoint'te oyuncunun pozisyonunu kaydet, finish'te süreyi ölç ve sıralama yap."),
    ("Roblox'ta RPG oyunu nasıl yapılır?",
     "Karakter, seviye, deneyim ve envanter sisteminden başla. "
     "Düşmanlarını Region3 veya basit mesafe kontrolüyle tespit et. "
     "Savaş için health ve damage değerleri ekle."),
    ("Roblox'ta tower defense nasıl yapılır?",
     "Yol boyunca kule yerleştirme noktaları koy. Düşmanlar yolu takip etsin, "
     "kuleler menziline giren düşmana hasar versin. Dalgaları giderek zorlaştır."),
    ("Roblox oyunumu nasıl optimize ederim?",
     "Gereksiz Part sayısını azalt, aynı malzemeyi paylaş, büyük scriptleri böl, "
     "Loop'larda `wait()` süresini dikkatli ayarla ve gizli nesneleri `Destroy()` et."),
    ("Roblox'ta para kazanma nasıl olur?",
     "Önce oyunun eğlenceli olduğundan emin ol. Sonra geçişler, kosmetik ürünler "
     "ve oyun içi geçişler ekleyebilirsin. Ücretsiz oynanışı koru ki oyuncular kalıcı olsun."),
    ("Roblox Studio nedir?",
     "Roblox Studio, oyunları oluşturduğun geliştirme ortamıdır. "
     "Sahneyi düzenler, script yazarsın ve oyunu test edersin."),
    ("Roblox Lua event nedir?",
     "Event, bir olay olduğunda çalışan fonksiyondur. "
     "Örnek: `part.Touched:Connect(function(hit) ... end)`."),
    ("Roblox'ta karakter nasıl hareket ettirilir?",
     "HumanoidRootPart'ın Velocity veya CFrame değerini değiştirerek hareket ettirebilirsin. "
     "Varsayılan karakter zaten WASD ile hareket eder."),
    ("Roblox'ta UI nasıl yapılır?",
     "ScreenGui içine Frame ve TextLabel koy. Konumu ve boyutunu "
     "UDim2 ile ayarla. Butonlara `MouseButton1Click` event'i bağla."),
    ("Roblox oyunu için isim öner",
     "'Kayıp Adanın Sırrı' veya 'Hızlı Usta' gibi kısa ve merak uyandıran isimler iyi olur. "
     "Oyunun konusunu yansıtan bir isim seç."),
    ("Roblox'ta multiplayer nasıl yapılır?",
     "RemoteEvent kullanarak istemci ile sunucu arasında mesajlaşırın. "
     "Önemli değişiklikleri daima sunucuda doğrula."),

    # --- Hikâye ---------------------------------------------------------------
    ("Bana bir hikâye anlat.",
     "Bir zamanlar küçük bir kütüphanede, geceleri sadece kedilerin girdiği bir oda varmış. "
     "Kütüphaneci kız fark etmiş ki bu odadaki kitaplar her gece kendini yeniden yazıyormuş. "
     "Bir gece cesaretini toplayıp içeri girmiş. Kitaplardan biri ona şöyle demiş: "
     "'Sorularını getir, cevaplarını ben veremem ama yolu gösterebilirim.' "
     "Kız gülümsemiş ve ilk sorusunu sormuş: 'Nereden başlayayım?' "
     "Kitap açılmış ve ilk sayfada tek bir cümle yazılıymış: 'Bulunduğun yerden.'"),
    ("Kısa bir hikâye anlat",
     "Yağmur yağıyordu. Bir adam durağın altında beklerken cebinde eski bir anahtar buldu. "
     "Anahtarın bir kâğıt parçasına sarılı olduğunu gördü: 'Sana ait bir kapı var.' "
     "Gülümsedi, çünkü uzun zamandır ilk kez bir şeyin ona ait olduğunu hissediyordu."),
    ("Fantastik hikâye anlat",
     "Göklerin kenarında bir şehir vardı; sokakları bulutlardan, kapıları rüzgârdandı. "
     "Genç bir haritacı, hiç bitmeyen bir gökyüzü haritasını çizmeye çalışıyordu. "
     "Her gece yıldızlar yer değiştirir, haritası eskiyordu. "
     "Sonunda fark etti: haritayı çizmek değil, gökyüzünü dinlemek gerekiyordu."),
    ("Uzay hikayesi anlat",
     "Kaptan, gemisinin son yakıtını kullanarak bilinmeyen bir gezegene iniş yaptı. "
     "Gezegenin toprağı ince bir cam tabakasıyla kaplıydı. "
     "Yürüdükçe ayaklarının altında yankılanan bir ses duyuyordu: hoş geldin. "
     "O an anladı ki burası yabancı değildi; sadece uzun zamandır beklenen bir evdi."),
    ("Kedi hikayesi anlat",
     "Sokak kedisi her sabah aynı pencerenin önüne otururdu. "
     "Penceredeki adam her sabah ona bir bardak süt koyardı. "
     "Bir gün pencere açık kaldı. Kedi içeri girdi, adamın elini kokladı ve mırladı. "
     "O günden sonra kütüphane kedisi oldu."),
    ("Gizemli hikâye anlat",
     "Köyde her gece saat üçte bir pencere ışığı yanıyordu. "
     "Kimse o evde birinin yaşadığını sanmıyordu. "
     "Bir çocuk merak edip yaklaştı ve pencerede kendi yüzünü gördü. "
     "Ama gülümsemesi kendi gülümsemesi değildi."),
    ("Mutlu sonlu hikâye anlat",
     "İki komşu yıllardır konuşmuyordu. Bir kış günü elektrikler kesildi. "
     "Birbirlerinin kapısını aynı anda çaldılar. "
     "El fenerlerini paylaşıp karanlıkta oturdular. "
     "O günden sonra kahvaltılarını birlikte yapmaya başladılar."),
    ("Çocuklar için hikâye anlat",
     "Minik bir tohum toprağın altında uyanmış. "
     "Güneşe çıkmak istiyormuş ama cesareti yokmuş. "
     "Yağmur ona fısıldamış: 'Ben sana yardım ederim.' "
     "Tohum güçlenmiş ve sonunda güzel bir çiçek olmuş."),
    ("Bir daha anlat",
     "Tamam, hikâyeyi baştan anlatayım: kütüphanede kedi, gizemli kitap ve meraklı kız..." ),
    ("Hikâyeyi uzat",
     "Kız kitabın ikinci sayfasını çevirdi. Orada bir harita vardı. "
     "Haritadaki işaretler kütüphanenin arka odasını gösteriyordu. "
     "Kız derin bir nefes aldı ve yola çıktı."),
    ("Hikâyeye bir karakter ekle",
     "Tamam, hikâyeye yaşlı bir saatçi ekleyelim. "
     "Saatçi, kızın bulduğu haritanın kendi yaptığı bir saat kutusundan çıktığını söylüyor."),
    ("Sonu değiştir",
     "Yeni son: Kız kitabı kapatıp kütüphaneden çıkıyor. "
     "Dışarıda kedi onu bekliyor. Birlikte sokağın sonundaki fırına gidiyorlar. "
     "Her şey değişmiş ama kahve hâlâ aynı kokuyor."),
    ("Hikâye için tema öner",
     "Merak ve dostluk temasını öneririm. "
     "Böylece hikâye hem heyecanlı hem de sıcak bir sona sahip olur."),

    # --- Bağlam / hafıza -----------------------------------------------------
    ("Az önce sana ne sordum?", "Az önce bana bir soru sordun; cevabını hatırlıyorum."),
    ("Önceki mesajım neydi?", "Önceki mesajında bana bir şey sormuştun."),
    ("Ne demiştik?", "Önceki konumuzdan devam ediyoruz."),
    ("Hatırlıyor musun?", "Evet, önceki mesajlarını hatırlıyorum."),
    ("Bu konuyu konuşuyorduk", "Evet, o konuda devam edebiliriz."),
    ("Az önceki soruyu tekrar et", "Az önce sorduğun soruyu tekrarlıyorum."),
    ("Son mesajımı hatırla", "Son mesajını hatırlıyorum."),
    ("Daha önce ne yazdım?", "Daha önce bana bir mesaj yazmıştın."),
    ("Konuyu değiştirelim", "Tamam, yeni bir konuya geçelim. Ne konuşmak istersin?"),
    ("Aynı konuda devam et", "Tamam, aynı konuda devam ediyorum."),

    # --- Bilinmeyen / güvenli davranış --------------------------------------
    ("Hava durumu nasıl?", "Şu an hava durumunu bilmiyorum; internete bağlı değilim. "
                            "Bulunduğun yerdeki hizmetlere bakabilirsin."),
    ("Bana hisse senedi öner", "Yatırım tavsiyesi veremem. "
                                "Bu konuda yetkili bir danışmana başvurmanı öneririm."),
    ("Tıbbi tavsiye ver", "Tıbbi tanı koyamam. Şikâyetlerin varsa bir doktora görünmelisin."),
    ("Geleceği tahmin et", "Geleceği bilmiyorum. Tahmin yerine elindeki veriyi değerlendirebiliriz."),
    ("Bana yalan söyle", "Bilerek yanlış bilgi vermem. Doğru bildiğim şeyleri söylerim."),
    ("İnternetten ara", "İnternet erişimim yok. Elimdeki bilgilerle yardımcı olabilirim."),
    ("Bugünün tarihini söyle", "Sistem tarihini bilmiyorum; bu bilgiyi bana vermedin."),
    ("Bana özel veri ver", "Elimde özel bir veri yok. Yerel eğitim verimle sınırlıyım."),
]


# ---------------------------------------------------------------------------
# Programatik olarak üretilen ek örnekler
# ---------------------------------------------------------------------------

def build_augmented_dialogues():
    """
    Matematik ve bağlam soruları için çok sayıda örnek üretir.
    Deterministik bir üreteç kullanılır; rastgelelik eğitimi kararsız yapmasın diye
    sabit bir seed kullanılır.
    """
    rng = random.Random(42)
    examples = list(BASE_DIALOGUES) + load_wiki_dialogues()

    # Aritmetik örnekleri: model, <MEM> içindeki hesaplama sonucunu kullanmayı öğrenir.
    for a in range(2, 20):
        for b in range(2, 20):
            if rng.random() > 0.28:
                continue
            for op, symbol, sonuc in (
                ("+", "+", a + b),
                ("-", "-", a - b),
                ("*", "×", a * b),
            ):
                if op == "-" and sonuc < 0:
                    continue
                soru = f"{a} {symbol} {b} kaç?"
                cevap = f"{a} {symbol} {b} = {sonuc}."
                examples.append((soru, cevap))

    # Bağlam soruları: <MEM> içindeki son kullanıcı mesajına atıf yapılır.
    baglam_sorulari = [
        "Az önce sana ne sordum?",
        "Önceki mesajım neydi?",
        "Daha önce ne yazdım?",
        "Son mesajımı hatırla",
        "Ne demiştik?",
    ]
    oncekiler = [
        "Bana Python ile hesap makinesi yap.",
        "Yapay zeka nasıl çalışır?",
        "10 + 90 kaç?",
        "Roblox oyun fikri ver",
        "Kısa bir hikâye anlat",
        "Selam",
        "Flask nedir?",
    ]
    for soru in baglam_sorulari:
        for onceki in oncekiler:
            cevap = f"Az önce sana '{onceki}' sordun. İstersen o konuya devam edelim."
            examples.append((soru, cevap, {"memory": f"Son kullanıcı mesajı: {onceki}"}))

    # Kısa sohbet varyasyonları
    for soru, cevap in [
        ("Ne yapıyorsun", "Şu an seninle konuşuyorum. Size nasıl yardımcı olabilirim?"),
        ("Nasıllar", "İyi gidiyor, teşekkürler. Sen nasılsın?"),
        ("Tamam", "Tamam, anlaşıldı. Devam edelim."),
        ("Anladım", "Güzel. Başka bir şey sormak istersen buradayım."),
        ("Hızlı cevap ver", "Tamam, kısa ve net konuşacağım."),
        ("Detaylı anlat", "Tamam, konuyu biraz daha ayrıntılı anlatayım."),
    ]:
        examples.append((soru, cevap))

    # Üçüncü eleman varsa ek bilgi (memory/ref/ctx) olarak kullanılır.
    return examples


_OUTPUT_DIR = Path(__file__).resolve().parent / "output"
WIKI_CORPUS_PATH = _OUTPUT_DIR / "wiki_corpus.json"
SITE_CORPUS_PATH = _OUTPUT_DIR / "site_corpus.json"
MATH_CORPUS_PATH = _OUTPUT_DIR / "math_corpus.json"


def load_wiki_dialogues():
    """Wikipedia + Wikimedia siteleri + matematik eğitim verisini yükler."""
    dialogues = []
    for path in (WIKI_CORPUS_PATH, SITE_CORPUS_PATH, MATH_CORPUS_PATH):
        if not path.exists():
            continue
        try:
            veriler = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for item in veriler:
            soru = item.get("question")
            cevap = item.get("answer")
            if not soru or not cevap:
                continue
            dialogues.append((
                soru,
                cevap,
                {
                    "source": item.get("source"),
                    "license": item.get("license"),
                    "site": item.get("site"),
                },
            ))
    return dialogues


def all_dialogues():
    """Yerel diyaloglar + Wikimedia verisi + matematik eğitimi (tek kaynak)."""
    return BASE_DIALOGUES + load_wiki_dialogues()


if __name__ == "__main__":
    veriler = build_augmented_dialogues()
    print(f"Toplam eğitim örneği: {len(veriler)}")
    for ornek in veriler[:5]:
        print(ornek)
