# Qwen3-0.6B Tam Karşılaştırma Analizi

## Protokol

Altı matematik görevi, üç sampling seed'i ve beş koşul karşılaştırıldı: direct, görünür text reasoning ve expert başına 1/5/10 latent adım kullanan üç-agent KV-cache zinciri. Bütün koşullar aynı Qwen3-0.6B modeli, görev metinleri, `temperature=0.7` ve `top_p=0.95` ile çalıştı. Latent koşullarda resmî alignment matrisi, adım-başına L2 norm eşleme, incremental KV-cache ve ayrı Judger kullanıldı. Literal `<think>` prefix'i kapalıydı.

Otomatik `answer_mentioned` metriği LaTeX kesirlerini kaçırdığı ve tesadüfi sayı geçişlerini doğru sayabildiği için nihai doğrulukta kullanılmadı. Toplam 90 ham cevap matematiksel tutarlılık ve final sonuç açısından manuel değerlendirildi.

## Ana sonuç

| Koşul | Doğru | Accuracy | Ortalama görünür token | Ortalama süre |
|---|---:|---:|---:|---:|
| Direct | 14/18 | %77,8 | 251 | 125,5 sn |
| Text reasoning | 15/18 | %83,3 | 322 | 160,7 sn |
| Latent 1 | 11/18 | %61,1 | 257 | 135,5 sn |
| Latent 5 | 13/18 | %72,2 | 218 | 121,1 sn |
| Latent 10 | 13/18 | %72,2 | 223 | 130,5 sn |

Bu deneyde latent reasoning accuracy avantajı sağlamadı. En iyi latent sonuç `13/18` ile direct koşuldan bir, text reasoning koşulundan iki cevap geride kaldı. Latent-5, text reasoning'e kıyasla yaklaşık %32 daha az görünür token ve %25 daha az süre kullandı; ancak 11,1 yüzde puanı accuracy kaybetti. Direct'e göre yaklaşık %3,5 daha hızlı olmasına rağmen 5,6 yüzde puanı daha düşük accuracy verdi.

`generated_tokens` yalnızca Judger'ın görünür çıktısını ölçer. Expert prompt tokenları, latent pozisyonlar ve cache maliyeti bu sütunda görünmez; duvar saati bunları içerdiği için gerçek sistem maliyetini daha iyi temsil eder.

## Latent adım ablasyonu

| Expert başına latent adım | Doğru | Accuracy |
|---:|---:|---:|
| 1 | 11/18 | %61,1 |
| 5 | 13/18 | %72,2 |
| 10 | 13/18 | %72,2 |

Bir adımdan beş adıma çıkmak iki ek doğru cevap getirdi. Beşten ona çıkmak toplam doğruluğu artırmadı. Bu örneklemde daha uzun latent rollout monoton bir kalite artışı üretmedi; 5 step daha iyi hız–doğruluk noktasıdır.

## Görev bazlı davranış

- `discount-001` ve `rate-001`: Bütün yöntemler ve seed'ler doğru. Bu görevler yöntemleri ayırt etmek için fazla kolay.
- `fraction-001`: Direct `3/3`, text `2/3`, latent-1 `2/3`, latent-5 `3/3`, latent-10 `2/3`. Beş latent adım burada en iyi latent noktadır; on adım bir seed'i `70 litre` yanlışına götürdü.
- `production-001`: Direct ve text `1/3`; latent-1 ve latent-5 `0/3`; latent-10 `1/3`. Model çoğunlukla bakım süresini çıkarmayı veya `18 parça / 12 dakika` oranını doğru uygulamayı başaramadı. Latent cache aynı temel problem yorumlama hatasını düzeltmedi.
- `probability-001`: Text ve bütün latent ayarlar `3/3`; direct `2/3`. Bu görevde reasoning koşulları faydalı oldu.
- `algebra-001`: Text `3/3`, direct `2/3`; latent-1 `0/3`, latent-5 ve latent-10 `1/3`. Latent zincir sık sık “sekiz yıl sonra” ifadesini dört yıl olarak kullandı veya cebirsel işareti bozdu. Bir latent-1 çıktısı 1024-token tavanına ulaşıp tutarlı sonuca varamadı.

Kolay iki görev çıkarıldığında direct `8/12`, text `9/12`, latent-1 `5/12`, latent-5 `7/12` ve latent-10 `7/12` olur. Dolayısıyla latent dezavantaj yalnızca kolay soruların tavan etkisinden kaynaklanmıyor.

## Trajectory tanısı

Alignment bütün latent pozisyonları `0.925069` hedef normuna çok yakın tuttu; gözlenen aralık yaklaşık `0.9250688–0.9250692`. Bu, sayısal ölçek eşlemesinin başarıyla çalıştığını gösterir fakat semantik doğruluğu garanti etmez.

10-step Critic trajectory'sinde ardışık hidden cosine step 2'de yaklaşık `0.22` iken step 4'te `0.91`, step 9–10'da yaklaşık `0.96` seviyesine çıktı. Hidden yönleri giderek birbirine yaklaşırken doğruluk 5-step'in üzerine çıkmadı. Bu örneklem, latent durumların kararlı bir yöne yakınsamasının doğru reasoning'e eşit olmadığını destekliyor.

Logit entropy ilk adımda yaklaşık `0.78`, orta adımlarda `3.6–3.7`, son adımda `3.18` oldu. Dolayısıyla eski tek-token çöküşünden farklı olarak burada düşük entropili mekanik bir çöküş yok; modelin token projeksiyonu daha dağınık kalırken hidden trajectory yüksek cosine'lı bir bölgeye yakınsıyor.

## Sonuç

Qwen3-0.6B üzerinde repo tarzı latent mekanizma teknik olarak çalıştı: alignment normu stabil kaldı, latent embedding'ler autoregressive geri beslendi, KV-cache agentlar arasında büyüdü ve Judger cevap üretti. Fakat bu çalışma biçimi çözüm kalitesinde direct veya text reasoning üstünlüğü üretmedi.

En dürüst yorum, yöntemin bu model ve görev ölçeğinde bir hız–doğruluk takası sunduğudur. Latent-5 görünür text reasoning'den daha kısa ve hızlıdır, ancak daha az doğrudur. Sonuç makalenin daha büyük Qwen modellerindeki iddialarını doğrudan çürütmez; 0.6B model kapasitesi, yalnızca altı yerel görev ve resmî benchmarktan farklı prompt/agent rolleri genellemeyi sınırlar.

## Sınırlamalar

- Örneklem altı görev ve görev başına üç seed ile küçüktür.
- Latent expert rollout deterministiktir; seed latent cache'i değil, esas olarak Judger decoding'ini değiştirir.
- Roller resmî `Planner → Critic → Refiner` yerine `Analyst → Verifier → Critic` olarak uyarlanmıştır.
- Alignment, norm eşleme, cache aktarımı ve agent rolleri birlikte kullanıldı; bu koşu tek tek bileşenlerin nedensel ablasyonu değildir.
- `20/40` step koşulları süre nedeniyle önceden iptal edildi ve sonuçlara dahil edilmedi.
