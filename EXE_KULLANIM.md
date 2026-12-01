# Yerel AI Asistanı — Windows .exe

## Kullanım

1. `dist/YerelAI.exe` dosyasını indirin.
2. Çift tıklayın.
3. **Uygulama penceresi** açılır (adres çubuğu ve sekmeler olmadan). Arayüz yerel sunucudan (`http://127.0.0.1:5000`) yüklenir ama normal tarayıcı sekmesi gibi görünmez.
4. Sohbet başlar. Pencereyi kapatınca uygulama tamamen kapanır.

İlk açılışta tek dosyalık paket kendini geçici klasöre açtığı için 10-20 saniye sürebilir.

## Notlar

- Model, tokenizer, eğitim verisi ve arayüz **exe'nin içindedir**; ayrıca model indirmenize gerek yok.
- Eğitim verisi: **10.000+ Wikipedia + Vikisözlük/Vikisöz/Vikigezgin/Vikikitap + 11.600 matematik** örneği (toplam ~22.300 dış kaynak, 32.411 eğitim örneği).
- API anahtarı, Ollama veya ücretli servis gerekmez.
- İnternet yalnızca yerel cevap bulunamadığında ücretsiz Wikipedia API araması için kullanılır.
- Ajan hafızası: "kedi: evcil bir hayvan" yazarak bir kavramı öğretebilirsiniz; bir daha sorduğunuzda hatırlar ve her seferinde farklı ama doğru bir ifadeyle cevap verir. Bilmediği bir şeyi otomatik olarak Wikipedia'dan araştırıp hafızasına ekler.
- Matematik: toplama/çıkarma/çarpma/bölme, yüzde, ortalama, denklem, alan-çevre, hız-süre, indirim, dizi toplamı, oran, birim dönüşümü gibi soruları **adım adım düşünerek** çözer.
- Düşünme modu: alttaki "🧠 Düşünme: Açık" düğmesiyle adım adım akıl yürütmeyi açıp kapatabilirsiniz (kapalıyken sadece sonuç gösterilir).
- Uygulama penceresi için Edge veya Chrome kullanılır (Windows 10/11'de Edge hazır gelir). Hiçbiri yoksa normal tarayıcı açılır.
- Başka port kullanmak isterseniz komut satırında `set PORT=5001` ardından `YerelAI.exe` çalıştırın.
- Sorun olursa `%LOCALAPPDATA%\YerelAI\uygulama.log` dosyasına bakın.

## Yeniden derleme

```bat
python build_exe.py
```

Çıktı: `dist/YerelAI.exe`
