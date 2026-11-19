# Resmî LatentMAS — RTX 5090 Deneyleri

> Mentör için güncel başlangıç noktası [README.md](README.md). Bu genel dört-benchmark scriptinin güncel varsayılanları `Samples=25`, `Seed=67` (toplam 300 kayıt). Aşağıdaki 100 soruluk protokol için parametreler açıkça verilmiştir; CRUXEval/Qwen3-4B deneyi ayrı bir akıştır.

Bu akış, yazarların LatentMAS implementasyonunu değiştirmeden yeni benchmarklarda çalıştırır. Proje katmanı yalnızca veri yükleme, cevap puanlama, ölçüm ve kesintiden devam işlerini üstlenir.

## Deney tasarımı

Her benchmark için aynı örnekler üzerinde üç resmî yöntem karşılaştırılır:

1. `baseline`: tek agent
2. `text_mas`: planner → critic → refiner → judger, metin aktarımı
3. `latent_mas`: aynı agent yapısı, latent rollout ve KV working memory

Yeni benchmarklar:

| Ad | Alan | Final örnek |
|---|---|---:|
| `math500` | Yarışma matematiği | 100 |
| `bbeh` | Zor genel reasoning | 100 |
| `musr` | Uzun bağlam ve soft reasoning | 100 |
| `cruxeval_o` | Python output prediction | 100 |

Upstream commit:

```text
9a9e4d331eb11430bd9e64754c6b252b06d73031
```

Dataset revision'ları da kod içinde tam commit hashleriyle sabitlenmiştir. Her koşunun bütün ayarları `manifest.json` dosyasına yazılır.

## Windows kurulumu

```powershell
git clone --branch cuda-rtx5090 https://github.com/shoodann/internship-2026.git
cd internship-2026
py -3.12 -m venv .venv-cuda
.\.venv-cuda\Scripts\python.exe -m pip install --upgrade pip
.\.venv-cuda\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-cuda\Scripts\python.exe scripts\setup_official_latentmas.py
```

GPU ve upstream doğrulaması:

```powershell
nvidia-smi
.\.venv-cuda\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
git -C external/LatentMAS rev-parse HEAD
```

Model ve datasetler ilk çalıştırmada Hugging Face üzerinden otomatik indirilir. Model cache'i kullanıcı profilindeki Hugging Face cache dizininde, sonuçlar ise repo içindeki `experiments/official-*` klasörlerinde tutulur.

Her tamamlanan soru `results.jsonl` dosyasına anında eklenir. Süreç kesilirse aynı komutu yeniden çalıştırmak tamamlanmış `item_id` değerlerini atlayarak devam eder. Özet tablo `summary.csv` olarak yazılır.

## Smoke test

GPU koşusundan önce Windows puanlayıcı kontrolü:

```powershell
.\.venv-cuda\Scripts\python.exe -m latentmas_official.scoring
```

Kontrol doğru ve yanlış bir cevabı sınar. MATH-500 runner da bunu model yüklemeden önce otomatik çalıştırır; başarısızsa GPU deneyi başlamaz. Math-Verify bağımsız bir Python sürecinde çalışır; iç multiprocessing timeout'ları kapatılır ve ana süreç 30 saniyelik sınırı uygular. Böylece Windows spawn/handle yoluna ihtiyaç kalmaz. Bu kontrolün başarısız olması kuruluma ait stderr ile görünür.

Soru puanlanırken hata oluşursa ham cevap korunur, `correct=null` ve `scoring_error` kaydedilir. Bu kayıtlar yanlış cevap sayılmamalıdır; toplu rapor tamamlanma kontrolünü başarısız yapar ve doğrulukları geçici kabul eder. Eski smoke sonuçlarını yeni testle karıştırmamak için farklı çıktı klasörü kullan; eski cevapları silme:

```powershell
.\.venv-cuda\Scripts\python.exe -m latentmas_official.run --benchmark math500 --method baseline --samples 5 --smoke --output experiments/official-smoke-fixed/math500/baseline
```

Önce her benchmarktan beş örnek ve üç yöntem çalıştırılır. `--smoke`, `--samples` daha yüksek olsa bile koşuyu beş örnekle sınırlar.

Örnek MATH-500 komutları:

```powershell
.\.venv-cuda\Scripts\python.exe -m latentmas_official.run --benchmark math500 --method baseline `
  --model Qwen/Qwen3-8B --samples 5 --smoke --max-new-tokens 2048 `
  --output experiments/official-smoke/math500/baseline

.\.venv-cuda\Scripts\python.exe -m latentmas_official.run --benchmark math500 --method text_mas `
  --model Qwen/Qwen3-8B --samples 5 --smoke --max-new-tokens 2048 `
  --output experiments/official-smoke/math500/text-mas

.\.venv-cuda\Scripts\python.exe -m latentmas_official.run --benchmark math500 --method latent_mas `
  --model Qwen/Qwen3-8B --samples 5 --smoke --latent-steps 10 `
  --max-new-tokens 2048 --latent-space-realign `
  --output experiments/official-smoke/math500/latent-mas-s10-realign
```

Aynı komutlarda `--benchmark` değerini `bbeh`, `musr` ve `cruxeval_o` olarak değiştir.

Dört benchmark ve üç yöntemin tamamını sırayla çalıştıran tek komut:

```powershell
.\scripts\run_official_smoke.ps1
```

Script her koşunun başlangıcını ve sonuç klasörünü terminale yazar; bir koşu hata verirse sonraki koşuya geçmeden durur.

Smoke testte kontrol edilecekler:

- Model ve dataset sorunsuz yükleniyor mu?
- Her yöntem beş satır üretiyor mu?
- `results.jsonl` ve `summary.csv` oluşuyor mu?
- Ham cevap, gold ve parsed prediction makul mü?
- GPU belleği ve süre alanları doluyor mu?
- Aynı komut yeniden çalıştırılınca tamamlanan sorular atlanıyor mu?

## Final koşu

Smoke test doğrulandıktan sonra tam karşılaştırmayı tek komutla başlat:

```powershell
.\scripts\run_official_full.ps1 -Samples 100 -Seed 42
```

Bu script dört benchmark × üç yöntem × 100 soru, yani toplam 1.200 örnek-yöntem koşusu çalıştırır. Sıra `baseline → text_mas → latent_mas` şeklindedir. Bütün koşullarda aynı seed ile aynı benchmark altkümesi kullanılır.

Bir hata veya elektrik kesintisi olursa aynı komutu tekrar çalıştır. Runner mevcut `results.jsonl` dosyalarını okuyup bitmiş soruları atlar; tamamlanan yöntemleri yeniden üretmez. Farklı bir model veya örnek sayısı gerektiğinde:

```powershell
.\scripts\run_official_full.ps1 -Model "Qwen/Qwen3-8B" -Samples 100 -Seed 42
```

Tek bir koşuyu elle çalıştırmak için `--smoke` kaldırılır ve `--samples 100` kullanılır:

```powershell
.\.venv-cuda\Scripts\python.exe -m latentmas_official.run --benchmark musr --method latent_mas `
  --model Qwen/Qwen3-8B --samples 100 --seed 42 --latent-steps 10 `
  --max-new-tokens 2048 --latent-space-realign `
  --output experiments/official-final/musr/latent-mas-s10-realign
```

Tamamlandığında şu birleşik raporlar otomatik oluşur:

- `experiments/official-final/reports/completion.json`: 12 koşulun gerçekten 100/100 tamamlanma kontrolü
- `experiments/official-final/reports/condition_summary.csv`: benchmark × yöntem doğruluk, süre, token ve GPU bellek özeti
- `experiments/official-final/reports/method_summary.csv`: üç yöntemin bütün benchmarklardaki toplu karşılaştırması

Tam koşu sırasında ilerlemeyi görmek için ikinci bir PowerShell penceresinde:

```powershell
Get-ChildItem experiments/official-final -Recurse -Filter results.jsonl |
  ForEach-Object { "{0}: {1} satır" -f $_.Directory.Name, (Get-Content $_.FullName).Count }
```

## Kontrollü deney kuralları

- Bütün yöntemler aynı `--seed 42` ile seçilmiş aynı 100 soruyu kullanır.
- Seed burada ağırlıklı olarak dataset altkümesini ve resmî sampling akışını sabitler.
- Önce yalnızca sequential prompt kullanılır; hierarchical ayrı bir deneydir.
- Latent step ve realignment ayarları test sonuçlarına bakarak değiştirilmez.
- Hiperparametre aranacaksa final 100 sorudan ayrı calibration örnekleri kullanılır.
- HF backend ana replikasyondur; vLLM bu dalın ilk aşamasında kullanılmaz.

## Kaydedilen alanlar

`results.jsonl` şunları saklar. MATH-500 eşdeğerliği Hugging Face Math-Verify ile değerlendirilir; diğer görevlerde kontrollü exact/literal karşılaştırma kullanılır:

- Ham model cevabı ve parsed prediction
- Gold cevap ve doğruluk
- Bütün resmî agent trace'leri
- Toplam üretilen agent token sayısı
- Soru süresi
- Peak CUDA allocation
- Latent step ve realignment ayarı

Model ağırlıkları ve Hugging Face cache dosyaları Git'e eklenmez. Nihai JSONL/CSV sonuçları `experiments/` altında oluşur ve incelemeden sonra seçilerek Git'e alınabilir.

