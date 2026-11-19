# BBEH — Qwen3-4B deneyi

25 dengeli soru, üç resmî yöntem, agent başına 4096 metin tokenı, 10 latent adım ve seed 67. Seed bir tekrar döngüsü değildir; aynı soru listesini ve sampling başlangıcını sabitler. Smoke, aynı 25 sorunun ilk üçünü çalıştırır. Full toplam 75 soru-yöntem koşusudur. Bütün puanlama elle yapılır.

## Mevcut klonu güncelle

Devam eden eski deneyi durduracaksan Ctrl+C kullan; tamamlanmış JSONL kayıtları korunur. Aynı GPU'da eski ve yeni koşuyu beraber başlatma. Repo klasöründe sırayla:

```powershell
git status --short
git fetch origin
git switch cuda-rtx5090
git pull --ff-only origin cuda-rtx5090
.\.venv-cuda\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-cuda\Scripts\python.exe scripts\setup_official_latentmas.py
```

`git status` yerel değişiklik gösterirse bunları silme veya zorla checkout yapma; değişiklikleri koruyarak güncelle. Yeni model ilk koşuda otomatik indirilir.

## Önce üç soruluk smoke

```powershell
.\scripts\run_bbeh_4b.ps1 -Stage Smoke
```

PowerShell izin engeli varsa yalnızca bu terminal için:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_bbeh_4b.ps1 -Stage Smoke
```

Kontrol: üç yöntemin results.jsonl dosyasında üçer kayıt, aynı item_id ve soru metinleri, generation_calls alanında token/süre/EOS/limit bilgisi olmalı. Otomatik doğru/yanlış kararı yok; `correct=null`, `evaluation_status=pending_manual` beklenir. Latent klasöründe aktivasyon NPZ dosyaları ve grafik oluşmalı. Terminal hata vermeden tamamlanması bu kontrollerin ve ham cevap incelemesinin yerini almaz.

## Ardından full

```powershell
.\scripts\run_bbeh_4b.ps1 -Stage Full
```

Smoke çıktıları `experiments/bbeh-qwen3-4b-smoke-001`, full çıktıları `experiments/bbeh-qwen3-4b-full-001` altında saklanır. Bunlar ayrı koşulardır; smoke cevapları full'e kopyalanmaz. Kesilirse aynı komut tamamlanmış soruları atlar. Sampling RNG durumu saklanmadığı için kesintili devam, kesintisiz koşuyla bit düzeyinde aynı sonuç garantisi vermez. Ayarlar farklıysa mevcut klasöre yazmak reddedilir.

## Kaydedilenler

- `manifest.json`: model, seçilmiş sorular, seed, prompt, bütçe ve tanı ayarları.
- `gpu-utilization.csv`: iki saniyede bir nvidia-smi GPU kullanım, VRAM ve güç örnekleri. Script sonunda izleme süreci kapanır. Aynı scripti tekrar başlatmak bu dosyayı yeniler; geçmiş kullanım kaydını korumak istiyorsan önce kopyala. CUDA çalışması tam GPU doygunluğu garantisi değildir; batch=1 resmî HF akışında CPU ve sıralı decoding beklemeleri olabilir.
- `generation_calls[].ttft_sec`: üretim çağrısından ilk tokena kadar geçen süre. `question_to_first_final_token_sec`: soru başlangıcından son çözücünün ilk tokenına kadar süre; önceki latent adımları da kapsar. İlk token `<think>` olabilir; bu, reasoning sonrası ilk cevap kelimesi değildir. Streamer'ın CPU'da ilk tokenı alma anı ölçülür, ağ gecikmesi yoktur.
- `results.jsonl`: her soru tamamlanınca ham final, gold, agent trace'leri, üretim süreleri, gerçek üretilen token sayıları, EOS ve token limitine ulaşma bilgisi.
- `summary.csv`: temel soru düzeyi ölçümler. Elle puanlama için ham JSONL cevaplarına bakılır; otomatik accuracy kullanılmaz.
- `activations/input_reference.npz`: ilk görülen en fazla 512 tokenın gerçek input embedding örneği; tüm vocabulary dağılımı değildir.
- `activations/item-*.npz`: latent yönteminde her alignment çağrısının raw hidden, matris sonrası ve norm eşlemesi sonrası vektörleri. NPZ dosyalarını ayrıca aktar; Git'e otomatik eklenmezler.
- `activations/alignment_distributions.png`: aktivasyon koordinatlarının ECDF/kuantil ve vektör normlarının karşılaştırması.
- `activations/alignment_statistics.csv`: ortalama, std, varyans, norm ve kuantiller.

Alignment kaydı, resmî fonksiyonun çıktısını gözlemler; algoritmayı değiştirmez. Dağılım vocabulary olasılığı değil, aktivasyon koordinatlarının ampirik dağılımıdır. Eğrilerin örtüşmesi garanti değildir; norm eşlemek bütün geometrinin veya reasoning kalitesinin eşleştiğini kanıtlamaz. Input örnekleri ile latent vektörlerin bağlam/pozisyon dağılımları farklıdır.

Tanı için CPU'ya kopyalama ve diske yazma ek yük getirir; süreler tanı açık koşullara aittir. NPZ yazma generation süresinin dışında olsa da latent vektör kopyalama yöntem süresine dahildir. Metin tokenı latent adım maliyetini temsil etmez. EOS olmadan limite ulaşan cevap ayrı bir tamamlanamama durumudur, otomatik yanlış cevap değildir. Son agent'ın metinsel reasoning yapabilmesi resmî akışın parçasıdır; bu koşuda düşünme biçimine ek kısıtlama uygulanmaz.

Grafiği model yüklemeden yeniden üretmek için:

```powershell
.\.venv-cuda\Scripts\python.exe -m latentmas_official.plot_alignment --input experiments/bbeh-qwen3-4b-full-001/latent_mas/activations
```
