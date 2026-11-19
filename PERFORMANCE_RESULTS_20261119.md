# Tamamlanan performans taraması

Kaynak commit `f6232ce`, oturum `experiments/performance/20261119T151317Z-16430`. Dört adayın ikişer üç-soruluk tekrarı ve kazananın dokuz-soruluk doğrulaması mevcut: 96 + 36 = 132 cevap. Kaynak kayıtlar değiştirilmedi. Altyapı READY ve performance-ready geçti. Dokuz logda serialization traceback veya destroy_process_group uyarısı bulunmadı. Yeni baseline prompt'u bu sonuçlarda yok.

## Profiller

| Mod | Prefill bütçesi | Pilot saniye/koşul | Ortalama GPU kullanımı | En yüksek VRAM | Final cevap limiti / tekrar | Seçim |
|---|---:|---:|---:|---:|---|---|
| Eager | 2048 | 34,49 | %79,0 | 24,73 GiB | 0 / 0 | Referans |
| CUDA Graph | 2048 | 29,96 | %88,3 | 24,84 GiB | 0 / 0 | Seçildi |
| Eager | 4096 | 38,06 | %79,7 | 24,93 GiB | 0 / 0 | Daha yavaş |
| CUDA Graph | 4096 | 35,18 | %86,9 | 25,29 GiB | 2 / 2 | Fazladan final limitleri nedeniyle elendi |

Skor iki tekrarın koşul başına ortalama sürelerinin medyanı. İki latent koşula da hazırlık+kendi finali atanır; skor fiziksel duvar süresi değildir. Prefill bütçesi tek scheduler iterasyonunda işlenen token bütçesidir; context uzunluğu veya cevap kotası değildir. Eager graph replay kapalı; graphs uygun işlemlerin graph olarak yakalanmasına izin verir.

Kazananın pilot skoru referanstan %13,1 düşük (yaklaşık 1,15x). Ancak tekrar başına çıktı tokenları 43.619'dan 44.930'a değişti. Referansla aynı output-ID dizisine sahip cevap oranı yalnız 2/12; bu accuracy değil. Diğer profiller de farklı örneklenmiş cevaplar üretiyor; saf motor hızlanması veya kalite korundu iddiası yok. Her profilin iki tekrarında token toplamları aynı, süreler yakın.

## Kazananın dokuz soruluk doğrulaması

| Koşul | Doğru / 9 | Başarısız / 9 | Saniye/soru | Üretilen token/soru | Çağrı token/s | Final cevap limitleri |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 8 | 1 | 19,69 | 2587 | 131,4 | 0 |
| TextMAS | 8 | 1 | 36,53 | 4547 | 124,5 | 0 |
| LatentMAS ON | 8 | 1 | 20,04 | 2411 | 127,5 | 0 |
| LatentMAS Direct | 4 | 5 | 4,13 | 386 | 128,4 | 1 |

Final içerikleri yayımlanmış verified_gold ile tek tek incelendi; eşdeğer tablo biçimleri ve Zebra dış boşluk/büyük-küçük harf farkları kabul edildi. Katı format skoru değil. İlk üç koşul yalnız Zebra 6x6 sorusunda başarısız. Direct: CRUX 406/752, Zebra 3x2 ve Hamiltonian doğru; CRUX 531, Zebra 6x2/6x6, shortest path ve minimum cycle başarısız. 6x2 cevabı kesilmiş; kalan dört direct cevap yanlış. Diğer üç koşulun Zebra 6x6 cevabı yanlış/bozuk; doğru cevaba ulaşılmış sayılmadı. Gerekçenin her cümlesi doğrulanmış kabul edilmez.

GPU doğrulama ortalaması %86,42, tepe resident 24,99 GiB, ortalama güç 456,3 W. İlk model tokenına ortalama TTFT baseline 0,029 s, TextMAS çağrıları 0,158 s, latent finaller 0,085 s. Başlangıçtan cevap aşamasının ilk tokenına baseline 18,46 s; latent ON 17,71 s. TextMAS 8,28 s değeri ajan çağrısı ortalamasıdır, bütün MAS'ın cevap gecikmesi değildir. Temsil çıkarımı ve ek prefill toplam sürelere dahildir.

Thinking bütçesinden zorunlu geçiş sayıları baseline 3, TextMAS'ın tüm ajanlarında 4, latent ON 2. Bunlar cevap limiti sayısı değildir. Yanlışlıkları çözmüyor ama bazı sorularda düşünme yüzünden cevapsız kesilmeyi önlüyor. Eski vLLM smoke'ta 6/8/6/6 olan başarı şimdi 8/8/8/4; graph/politika farkları birlikte değiştiğinden artışı tek bir nedene bağlayamayız. Dokuz soruluk pilot genel benchmark sonucu değil.

## 600 soru için süre

Dokuz-soruluk doğrulamadaki dört koşul ortalamalarının toplamı yaklaşık 80,4 saniye/soru. Bu toplam ortak latent hazırlığı iki kez fiyatlandırır; fiziksel koşuda hazırlık bir kez yapılır. 600 soru için yaklaşık 13 saat merkez tahmin. Uzun soruların seçildiği üç-soruluk pilot ise yaklaşık 20 saat yönünde bir tahmin veriyor. Bu iki küçük örnekleme dayalı planlama aralığı **13–20 saat**; istatistiksel güven aralığı değil. Yeni baseline prompt'u süreyi değiştirebilir. İlk 30–60 full sorudan benchmark bazında yeniden tahmin yapılmalı.

## Yeni baseline

`roles-v2-structured-baseline` sistem talimatı:

> Solve the supplied task accurately: plan an approach, critically check it for errors, refine it, then give the final answer. Follow the output contract.

Arkasına benchmark'ın mevcut çıktı sözleşmesi eklenir. Thinking açık, 4096 thinking +1024 cevap bütçesi korunur; görünür dört başlık zorunlu değil. Tek ajan dört işlevi kendi içinde izler; dört ayrı model çağrısına veya TextMAS ile eşit hesaplama bütçesine dönüşmez. Mevcut sonuçlar eski prompt'a aittir. Yeni prompt/code fingerprint eski READY'yi geçersiz kılar; yeni vLLM pilotu gerekir. Eski smoke'ların baseline talimatı yalnız açıkça tanınan legacy metinle tarihsel olarak doğrulanır; yeni baseline'ın GPU sınaması yerine geçmez.

```bash
git pull --ff-only origin main
unset VLLM_ALLOW_INSECURE_SERIALIZATION
bash scripts/mixed_wsl.sh performance experiments/readiness/20261119T100100Z-8040
# READY sonrasında:
bash scripts/mixed_wsl.sh full
```

Makine burada GPU koşusu başlatılmadı. Analiz ve 36 cevap incelemesi `experiments/performance-analysis-20261119/summary.json`; yeniden analiz `python scripts/review_performance_20261119.py`. Analiz scripti yalnız bu sabit oturumun manuel kararlarını içerir; yeni cevapları otomatik puanlamaz.
