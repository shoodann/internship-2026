# CRUXEval-O — Qwen3-4B

Güncel sürüm `002`: LatentMAS son çözücüsünde `enable_thinking=False` kullanılır ve yalnızca final cevap istenir. Planner, critic ve refiner aynı resmî promptlarla 10'ar latent adım yapar. Baseline ve TextMAS metinsel reasoning kullanır. Bu son çözücü ayarı, resmî varsayılan akışa göre açık bir deney değişikliğidir; manifestte `direct_latent_final=true` kaydedilir. Modelin açıklama yazmaması talep edilir; ham çıktı yine kontrol edilmelidir. Bu ayar modelin bütün iç hesaplamalarını kapatmak anlamına gelmez.

Güncel script `experiments/cruxeval-o-qwen3-4b-smoke-002` ve `experiments/cruxeval-o-qwen3-4b-full-002` klasörlerini kullanır. Aşağıdaki `001` yolları önceki sürüme aittir; grafik komutunda da `002` kullan.

Güncel deney, kısa Python fonksiyonlarının dönüş değerini tahmin eder. Kod üretme veya kod çalıştırma benchmarkı değildir. 25 rastgele soru seed 67 ile bir kez seçilir; üç yöntem aynı listeyi kullanır. Qwen3-4B, batch=1, agent başına 4096 token ve 10 latent adım kullanılır. Upstream resmî implementasyon değişmez; matematik prompt ailesine veri adaptörüyle bağlanır. Puanlama elle yapılır.

## Güncelleme

Eski BBEH koşusunu Ctrl+C ile durdur; bitmiş kayıtları koru. Repo klasöründe sırayla:

```powershell
git status --short
git fetch origin
git switch cuda-rtx5090
git pull --ff-only origin cuda-rtx5090
.\.venv-cuda\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-cuda\Scripts\python.exe scripts\setup_official_latentmas.py
```

Yerel değişiklik varsa silme veya zorla checkout yapma. Dataset ve model gerektiğinde otomatik indirilir.

## Smoke: üç soru, üç yöntem

```powershell
.\scripts\run_cruxeval_4b.ps1 -Stage Smoke
```

PowerShell engellerse `Set-ExecutionPolicy -Scope Process Bypass` yalnızca mevcut terminal için kullanılabilir.

Smoke full için seçilmiş aynı 25 sorunun ilk üçünü kullanır. Her yöntemde üç kayıt ve aynı soru listesi olmalı. `correct=null`, `evaluation_status=pending_manual` beklenir. Ham cevapları, token-limit/EOS bilgilerini, TTFT'yi ve latent aktivasyon grafiğini kontrol et.

## Full: 25 soru, üç yöntem

```powershell
.\scripts\run_cruxeval_4b.ps1 -Stage Full
```

Full toplam 75 soru-yöntem koşusudur. Sonuçlar `experiments/cruxeval-o-qwen3-4b-full-001`, smoke `experiments/cruxeval-o-qwen3-4b-smoke-001` altında. BBEH dosyalarıyla karışmaz. Kesilirse aynı komut bitmiş soruları atlar; farklı ayarlar için yeni klasör gerekir. Smoke ve full ayrı koşulardır. Kesintiden devam sampling RNG durumunu geri yüklemez.

Her yöntemde `manifest.json`, `results.jsonl`, `summary.csv` oluşur. JSONL her soru sonunda yazılır; soru sürerken o sorunun kaydı henüz yoktur. Agent çıktıları, gold, gerçek üretim tokenları, üretim süreleri, EOS/limit durumu, TTFT, soru başlangıcından final agent'ın ilk tokenına süre ve peak CUDA bellek kaydedilir. `gpu-utilization.csv` iki saniyelik GPU kullanım/VRAM/güç örneklerini tutar; yeniden başlatılırsa bu izleme dosyası yenilenir.

Latent yöntemde `activations/item-*.npz` raw hidden, matris sonrası ve norm sonrası vektörleri; `input_reference.npz` ilk 512 input tokenına kadar embedding örneklerini saklar. `alignment_distributions.png` ve `alignment_statistics.csv` koşu sonunda üretilir. NPZ dosyaları Git tarafından otomatik takip edilmez; sonuç aktarırken aktivasyon klasörünü dahil et.

Bu grafik vocabulary olasılıklarını değil aktivasyon koordinatlarının ampirik dağılımını gösterir. Norm eşlemesi dağılımların örtüşmesini garanti etmez. Aktivasyon kaydı ölçülen süreye ek yük getirir. TTFT'nin ilk tokenı `<think>` olabilir; nihai cevabın hazır olduğu an değildir. Son agent'ın metinsel reasoning yapması resmî akışın parçasıdır.

Grafiği tekrar üretmek için:

```powershell
.\.venv-cuda\Scripts\python.exe -m latentmas_official.plot_alignment --input experiments/cruxeval-o-qwen3-4b-full-001/latent_mas/activations
```
