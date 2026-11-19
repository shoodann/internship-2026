# Qwen3-8B full-tasks-001 — ara analiz

Bu deney tamamlanmadı. Dosyalar, kesilen koşunun kurtarılmış ara sonuçlarıdır; final accuracy tablosu olarak kullanılmamalıdır.

## Tamamlanma durumu

| Koşul | Tamamlanan satır | Planlanan satır |
|---|---:|---:|
| Direct | 24 | 24 |
| Visible text reasoning | 24 | 24 |
| Latent 1 | 16 | 24 |
| Latent 5 | 15 | 24 |
| Latent 10 | 15 | 24 |

Direct ve text sekiz görevin üç seed'ini tamamladı. Üç latent koşulun karşılaştırılabilir ortak alt kümesi `workshop`, `discount`, `crt`, `rate` ve `fraction` görevleridir.

## Ortak beş görevde maliyet

| Koşul | Koşu | Toplam saniye | Ortalama saniye | Ortalama üretilen token |
|---|---:|---:|---:|---:|
| Direct | 15 | 412.69 | 27.51 | 452.6 |
| Text reasoning | 15 | 599.75 | 39.98 | 529.3 |
| Latent 1 | 15 | 431.70 | 28.78 | 444.1 |
| Latent 5 | 15 | 435.80 | 29.05 | 445.3 |
| Latent 10 | 15 | 463.52 | 30.90 | 436.7 |

Bu ara veride latent koşullar visible text reasoning'den daha kısa sürmüş, fakat direct kontrolden hızlı olmamıştır. Süre farkının bir bölümü cevap uzunluğundan gelir; eski runner prompt ve latent tokenlarını ayrı kaydetmediği için tam compute-efficiency hesabı yapılamaz. Yeni runner bu ayrımı kaydeder.

## Başarı yorumu

- Basit görevlerde model tavana yakındır; tamamlanan ortak hücrelerde yöntemleri ayıran anlamlı hata sinyali oluşmamıştır.
- Direct ve text için `answer_mentioned=21/24` görünür. Kalan altı satır aslında üç seed × iki koşulda doğru `3/28` cevabını LaTeX biçiminde içerir. Otomatik alan nihai doğruluk değildir; ham cevaplar manuel değerlendirilecektir.
- Latent satırlar tüm görevleri tamamlamadığı için direct/text ile toplu accuracy karşılaştırması bilimsel olarak geçersizdir.
- Sonraki deney, tek deterministik koşu ve daha zor 10 görev kullanmalıdır. Seed sweep ancak özellikle varyans ölçmek istediğimizde geri eklenmelidir.

## Alignment gözlemi

Qwen3-8B `tied_word_embeddings=False` raporlamıştır. Paper-style matris beta 1 ile doğrudan uygulandığında aligned std `7.669`, input embedding std ise `0.0251` olmuştur; ölçek eşleşmemiştir. Ayrı calibration/validation ile seçilen global ölçek yaklaşık `0.01066` değeridir. Bu istatistiksel stabilizasyon semantik reasoning başarısının kanıtı değildir. Latent runner ayrıca her adımda hedef embedding normuna normalize ettiği için global ölçek çarpanı reasoning koşusunda büyük ölçüde iptal olur; matrisin yönsel dönüşümü ayrı değerlendirilmelidir.
