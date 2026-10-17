# Qwen3 deney ortamı

## Amaç

İlk smoke test, standart token generation yerine tek bir forward pass çalıştırarak aşağıdaki white-box erişimlerini doğrular:

- Logits
- Embedding dâhil tüm katman hidden state'leri
- Her transformer katmanının key-value cache'i

Bu üç çıktı doğrulanmadan latent autoregression veya agent'lar arası KV aktarımına geçilmemelidir.

## Donanım notu

Mevcut Windows makinede Radeon RX 550X (4 GB) tespit edildi. Yerel GPU deneylerinde DirectML kullanılacak; CPU ise doğruluk referansı ve fallback olarak korunacaktır.

Geliştirme sırası:

1. Pipeline'ı önce `Qwen/Qwen3-0.6B` ile doğrula.
2. Aynı testi hedef model `Qwen/Qwen3-4B` ile tekrarla.
3. DirectML ve CPU çıktılarını sayısal olarak karşılaştır.
4. Bilimsel ölçümleri daha güçlü hedef makinede BF16 ile tekrarla.

## Kurulum

Sanal ortam oluşturulduktan sonra proje editable modda kurulmalıdır:

```powershell
.\.venv-directml\Scripts\python.exe -m pip install -e ".[directml,dev]"
```

Küçük smoke test:

```powershell
.\.venv-directml\Scripts\python.exe -m latentmas_experiments.inspect_model --model Qwen/Qwen3-0.6B --backend directml
```

Qwen3-4B testi:

```powershell
.\.venv-directml\Scripts\python.exe -m latentmas_experiments.inspect_model --model Qwen/Qwen3-4B --backend directml
```

Alignment matrisi hesabı:

```powershell
.\.venv-directml\Scripts\python.exe -m latentmas_experiments.compute_alignment --model Qwen/Qwen3-0.6B --backend directml --output experiments/qwen3-0.6b/alignment-001
```

Script vocabulary'yi parçalar hâlinde işlediği için terminalde tamamlanan chunk sayısını gösterir. Sonuç olarak `alignment_matrix.pt` ve `alignment_summary.csv` üretilir.

## Deney ilkeleri

- Model ağırlıkları proje klasörüne kopyalanmayacak; Hugging Face cache kullanılacak.
- İlk doğrulamada attention tensor'ları istenmeyecek; bunlar bellek tüketimini ciddi biçimde artırır.
- Quantized çalışma yalnızca geliştirme ve performans karşılaştırması için kullanılacak.
- Alignment ve temsil geometrisi deneylerinin nihai sonuçları BF16 veya FP16 ile üretilecek.
- Her kurulum ve deney sonucu `experiment-log.md` dosyasına kaydedilecek.
