# 19 Kasım 2026 — mevcut GPU smoke sonuçları

Kaynak: `experiments/readiness/20261119T100100Z-8040`. Her yolda aynı 9 soru × 4 koşul = 36 kayıt; toplam 108. Yeni performans taraması henüz çalışmadı. Bunlar batch=1, eager, prefill2048, 4096 yeni token/ajan, Qwen3-4B BF16 ölçümleri.

## Altyapı

12 ön kontrol ve üç GPU koşusu geçmiş. Son pair-comparison FAIL'i TextMAS'ın üretilmiş geçmişlerini aynı sanan kontrolden kaynaklanıyordu. HF/replay ile vLLM/replay'de 9 hazırlık hash'i ve raw/matrix/aligned dizileri birebir aynı. Her koşunun TextMAS prompt'u kendi geçmişini doğru taşıyor (27/27 bağımlı prompt). Düzeltilmiş kontrol sabit rol/görev prompt'larını karşılaştırıyor; farklı üretilmiş metinler hata sayılmıyor.

## Hız ve bellek

| Yol | Baseline saniye/soru | TextMAS saniye/soru | Latent thinking saniye/soru | Latent direct saniye/soru | Ortalama GPU kullanımı | Tepe resident VRAM |
|---|---:|---:|---:|---:|---:|---:|
| HF/native-KV | 42.07 | 82.87 | 40.05 | 13.36 | %67.54 | 13.88 GiB |
| HF/replay | 42.33 | 83.23 | 37.32 | 14.44 | %67.14 | 13.99 GiB |
| vLLM/replay | 25.45 | 49.48 | 20.11 | 6.36 | %78.78 | 24.77 GiB |

Üretim çağrılarında toplam token / toplam çağrı süresi HF'de yaklaşık 60–62, vLLM'de 106–111 token/s. Bu yaklaşık 1.76 kat farktır; süreler prefill'i içerir, saf decode hızı değildir. Çıktılar ve uzunlukları değiştiğinden soru sürelerinden saf backend hızlanması çıkarılmaz. Latent süreleri ortak hazırlık + yalnız kendi finalini içerir. GPU telemetrisi sistem geneli; başka GPU işi olmadığı varsayımı kullanıcı tarafından denetlenmeli. Shared RAM kullanımı ölçülmedi.

## Cevap başarısı — kısmi manuel inceleme

CRUXEval-O'nun üç ve GT Bench'in üç sorusunda final cevaplar gold ile tek tek karşılaştırıldı. Biçimden bağımsız cevap içeriği değerlendirildi; düşünme içinde doğru sayı görülmesi final başarı sayılmadı. Final vermeden limite ulaşanlar ayrıca tamamlanmamış olarak tutuldu ve altı soruluk başarı paydasından çıkarılmadı.

| Yol | Baseline | TextMAS | Latent thinking | Latent direct |
|---|---:|---:|---:|---:|
| HF/native-KV | 5/6 | 6/6 | 5/6 | 2/6 |
| HF/replay | 5/6 | 6/6 | 4/6 | 3/6 |
| vLLM/replay | 5/6 | 6/6 | 5/6 | 4/6 |

İlk incelemede üç ZebraLogic sorusu bu tablodan ayrı tutuldu: `grid_mode.solution.rows` hücreleri `___` olan boş cevap şablonu. Aynı durum donmuş 200 soruluk Zebra bölümünde de var. Bu, veri hazırlamada atladığımız bir sorundu. Artık çözüldü: [AllenAI'nin kendi değerlendirme kodunun](https://huggingface.co/spaces/allenai/ZebraLogic/blob/main/eval_utils.py) kullandığı [WildEval/ZebraLogic](https://huggingface.co/datasets/WildEval/ZebraLogic) revision `0a473f5a0054835754ed156d5a79c6ce27178bb1` üzerinden yayımlanmış gerçek cevaplar alındı. 203 Zebra ID'si, puzzle metni ve başlık sırası birebir eşleşti. `data/mixed600-v1-answers.json` tüm 609 sorunun doğrulanmış anahtarını tutuyor; eski kayıtlar değiştirilmedi. Yeni kayıtlar bunu `verified_gold` olarak taşıyor.

**Dokuz sorunun tamamı için son manuel içerik değerlendirmesi:**

| Yol | Baseline | TextMAS | Latent thinking | Latent direct |
|---|---:|---:|---:|---:|
| HF/native-KV | 7/9 | 8/9 | 7/9 | 3/9 |
| HF/replay | 7/9 | 8/9 | 6/9 | 5/9 |
| vLLM/replay | 6/9 | 8/9 | 6/9 | 6/9 |

Zebra'da içerik puanlandı: eşdeğer tablo biçimleri ve dış boşluk/büyük-küçük harf farkları kabul edildi; tüm hücreler eşleşmeli. Bu, katı JSON-format accuracy değildir. 6x6 sorusunu hiçbir koşul doğru tamamlamadı. 3x2 tüm koşullarda doğru. 6x2 HF/native-KV direct ve vLLM baseline/latent-thinking'de tamamlanmış doğru final yok; diğerleri doğru. Tek tek kararlar ve raw cevaplar `experiments/readiness-analysis-20261119/manual-answer-review.json` içinde; `scripts/review_readiness_answers.py` bu sabit manuel kararları dışa aktarır, yeni cevapları otomatik yargılamaz. Bunlar küçük pilot sonuçlarıdır.

Detay: CRUX sample_406 ve sample_752 tüm thinking koşullarında doğru. sample_531 HF/native-KV latent thinking'de doğru, HF/replay ve vLLM latent thinking'de yanlış; üç latent-direct koşulda da yanlış. Hamiltonian sorusu tüm koşullarda doğru final verdi. Shortest-path sorusu baseline üç koşuda ve HF latent-thinking koşularında final olmadan kesildi; TextMAS üçünde de 100, vLLM latent-thinking de 100; direct yanlış (66/269/58). Minimum-cycle cevabı 3; HF direct iki yolda 4, vLLM direct 3; diğerleri doğru. Bu inceleme final cevabını puanlar, gerekçenin her adımının doğruluğunu garanti etmez.

## Token tavanı

Final ajanında tavana ulaşan soru sayısı (9 üzerinden):

| Yol | Baseline | TextMAS | Latent thinking | Latent direct |
|---|---:|---:|---:|---:|
| HF/native-KV | 2 | 0 | 2 | 1 |
| HF/replay | 2 | 0 | 2 | 0 |
| vLLM/replay | 3 | 0 | 2 | 0 |

Bu sayılar yalnız final ajanını kapsar; TextMAS'ın ara ajanları ayrıca limite ulaşabilir. Uzun latent-thinking çıktılarından birinde tekrarlayan `so.`/`and` örüntüsü var. Dolayısıyla tavanı 32K yapmak her durumda çözüme götürmez; döngüyü uzatabilir. Kullanıcı kararıyla yeni üretim politikası 4096 thinking + 1024 answer oldu; düşünme erken biterse hemen cevap aşaması, bütçe dolarsa açıkça kaydedilen yönlendirme + `</think>`. Thinking kapalı direct final yalnız 1024 cevap tokenı kullanır. Latent hazırlık değişmedi. Yukarıdaki sayılar eski toplam-4096 koşusuna aittir; yeni politikanın sonuçları henüz ölçülmedi. İkinci aşamadaki yeniden prefill maliyeti de ölçüme dahil edilir.

## Devam

```bash
git pull --ff-only origin main
bash scripts/mixed_wsl.sh performance experiments/readiness/20261119T100100Z-8040
```

Bu komut tarihsel kayıtları denetler; üç eski smoke'u tekrar üretmez. Güncel kod ve yeni thinking/answer politikasıyla performans taraması ve kazananın dokuz soruluk doğrulaması tamamlanınca seçilen profil yazdırılır. Sonra `bash scripts/mixed_wsl.sh full` kullanılabilir. PASS altyapı ve profil doğrulamasıdır; yeni cevapların doğruluğunu onaylamaz. Yeni HF karşılaştırması için ayrıca yeni GPU smoke gerekir.
