# Qwen3-0.6B ve Qwen3-8B — Hard Suite Karşılaştırması

## Kapsam

Bu rapor, iki modelin aynı 10 soruluk `hard-suite-001` deneyindeki ham cevaplarının manuel değerlendirmesine dayanır; bunlar resmî LatentMAS benchmark sonuçları değil, önceki özel rescue/stabilized deney düzeneğimizin sonuçlarıdır.

`answer_mentioned` doğruluk metriği olarak kullanılmamıştır: LaTeX kesirlerini kaçırmakta ve yanlış bir cevap beklenen sayıyı ara metinde geçirdiğinde false positive üretebilmektedir.

## 1. Yöntem doğruluğu

![Yöntem doğruluğu](accuracy_by_method.png)

**Tek cümlelik sonuç:** Qwen3-8B bütün multi-agent koşullarda %90'a ulaşırken Qwen3-0.6B en iyi durumda %30'da kaldı; bu küçük testte model kapasitesi yöntem seçiminden daha belirleyici oldu.

## 2. Latent adım ablasyonu

![Latent adım doğruluğu](accuracy_by_latent_step.png)

**Tek cümlelik sonuç:** 8B modelde latent-0, 1, 5 ve 10 adımın tamamı %90 verdiği için gerçek latent enjeksiyonun latent-0 kontrolüne ek doğruluk katkısı gösterilemedi.

## 3. Süre ve görünür token maliyeti

![Süre ve token maliyeti](time_and_token_cost.png)

**Tek cümlelik sonuç:** Latent-5 her iki modelde de TextMAS'tan daha az görünür token ve daha kısa süre kullandı, ancak 8B'de aynı doğruluğu korurken 0.6B'deki sonuçlar düşük başarı ve yalnızca 10 soru nedeniyle güçlü bir verimlilik iddiasına yetmiyor.

## Model başına tek cümlelik özet

- **Qwen3-0.6B:** En iyi latent-10 sonucu yalnızca `3/10` olduğundan küçük model bu zor sette güvenilir reasoning kapasitesi göstermedi.
- **Qwen3-8B:** TextMAS ve bütün latent koşullar `9/10` elde etti, fakat latent-0 da aynı skoru aldığı için başarının özel olarak latent düşünce adımlarından geldiği söylenemez.
- **Genel:** Ölçek artışı sonuçları dramatik biçimde iyileştirdi, buna karşılık mevcut özel düzeneğimiz paper'ın latent reasoning üstünlüğünü izole edemedi.

## Sayısal özet

| Model | Direct | TextMAS | Latent-0 | Latent-1 | Latent-5 | Latent-10 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 0/10 | 1/10 | 2/10 | 1/10 | 2/10 | 3/10 |
| Qwen3-8B | 7/10 | 9/10 | 9/10 | 9/10 | 9/10 | 9/10 |

## Sınırlamalar

- Örnek sayısı model ve koşul başına yalnızca 10'dur.
- Sorular el yapımıdır ve standart bir benchmark değildir.
- Bu runner resmî LatentMAS implementasyonunun birebir replikasyonu değildir.
- Tek seed kullanılmıştır.
- Süreler farklı model boyutları arasındaki donanım maliyetini gösterir; yalnızca yöntem kalitesini ölçmez.

