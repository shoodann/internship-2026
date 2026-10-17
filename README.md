# LatentMAS White-Box Experiments

Bu depo, *Latent Collaboration in Multi-Agent Systems* makalesindeki latent thought generation, input-output alignment ve KV-cache tabanlı çalışma belleği mekanizmalarını küçük modeller üzerinde yeniden kurmak ve incelemek için hazırlanmış deneysel bir araştırma ortamıdır.

Proje bir üretim inference sistemi değildir. Amaç; tensorlara white-box erişmek, makaledeki denklemleri kod seviyesinde doğrulamak, latent trajectory'leri ölçmek ve olumlu/olumsuz sonuçları yeniden üretilebilir artefact'larla saklamaktır.

## Araştırma kapsamı

- Input embedding, tüm hidden state'ler, logits ve katman bazlı KV-cache çıkarımı
- Ridge-regularized input-output alignment matrisi $W_a$
- Makale formülü ile resmî repo formülünün karşılaştırılması
- Hidden state'in embedding uzayına geri beslenmesi
- Adım-başına L2 norm eşleme
- Incremental KV-cache üzerinden latent rollout
- Expert → verifier → critic → judger agent zinciri
- Direct, görünür text reasoning ve latent reasoning kontrolleri
- Norm, varyans, entropy, top-token ve hidden cosine tanıları

## Durum

Ana geliştirme modeli `Qwen/Qwen3-0.6B`'dir. Qwen3-4B, Qwen3-1.7B ve Qwen2.5-1.5B FP16 modelleri 4 GB DirectML aygıtına sığmadığı için bu makinede kullanılmamıştır.

İlk tam karşılaştırma tamamlandı. Altı görev ve üç seed üzerinde direct `14/18`, görünür text reasoning `15/18`, latent-1 `11/18`, latent-5 `13/18` ve latent-10 `13/18` doğru cevap üretti. Latent-5 text reasoning'den yaklaşık `%25` hızlı ve `%32` daha kısa görünür çıktı üretmesine rağmen accuracy üstünlüğü sağlamadı.

![Reasoning method comparison](experiments/qwen3-0.6b/full-comparison-001-analysis/method_accuracy.png)

Bu sonuç yalnızca Qwen3-0.6B ve mevcut küçük görev seti için geçerlidir. Deney günlüğü başarısız koşuları, protokol değişikliklerini ve yarım kalan çalışmaları da içerir.

## Gereksinimler

- Windows 10/11
- Python `>=3.11,<3.13`
- DirectML için `torch-directml`
- Hugging Face Transformers 4.x
- Yeterli disk alanı ve yerel Hugging Face model cache'i

CPU backend desteklenir ancak generation belirgin biçimde daha yavaş olabilir. CUDA/ROCm bu çalışma ortamında doğrulanmamıştır.

## Kurulum

Repository'yi klonla ve proje köküne geç:

```powershell
git clone <repository-url>
cd LatentMAS
```

Proje kökünde sanal ortam oluştur:

```powershell
py -3.12 -m venv .venv-directml
```

PowerShell execution policy aktivasyon script'ini engelliyorsa ortamı aktive etmek zorunlu değildir. Sanal ortamın Python executable'ı doğrudan kullanılabilir:

```powershell
.\.venv-directml\Scripts\python.exe -m pip install --upgrade pip
.\.venv-directml\Scripts\python.exe -m pip install -e ".[directml,analysis,dev]"
```

Kurulumu kontrol et:

```powershell
.\.venv-directml\Scripts\python.exe -m pip check
```

## Model indirme

Scriptler `local_files_only=True` ve offline mod kullanır. Model önce Hugging Face cache'ine indirilmelidir.

Kontrollü ağlarda Xet/CAS yolu yavaşlayabilir. Standart HTTPS ile indirmek için yalnızca mevcut PowerShell oturumunda:

```powershell
$env:HF_HUB_DISABLE_XET = "1"
.\.venv-directml\Scripts\hf.exe download Qwen/Qwen3-0.6B --max-workers 3
```

Varsayılan Windows cache konumu:

```text
C:\Users\<kullanıcı>\.cache\huggingface\hub
```

Model ağırlıkları proje klasörüne veya Git deposuna eklenmez.

## Proje yapısı

```text
src/latentmas_experiments/
  artifacts.py                CSV yazma yardımcıları
  inspect_model.py            White-box smoke test
  analyze_forward.py          Forward-pass tensor ve istatistik analizi
  compute_alignment.py        Paper/official alignment matrisi hesabı
  apply_alignment.py          Alignment öncesi/sonrası dağılım analizi
  tune_alignment.py           Global scale calibration deneyi
  run_latent_reasoning.py     Tek görevli repository-style karşılaştırma
  run_rescue_experiment.py    Seed/step/expert kontrollü kurtarma deneyi
  reasoning_tasks.py          Deterministic görev havuzu
  latent_diagnostics.py       Entropy, top-token ve cosine ölçümleri
  analyze_full_comparison.py  Manuel etiketli özet ve PNG grafik üretimi
experiments/                   Deney bazlı CSV/PT/HTML çıktıları
Papers/                        İncelenen makaleler
experiment-log.md              Kronolojik deney günlüğü
presentation-notes.md          Sunum için kısa bilimsel bulgular
```

## Önerilen çalışma sırası

### 1. White-box smoke test

Modelin aygıta sığdığını ve gerekli tensorların erişilebilir olduğunu doğrular:

```powershell
.\.venv-directml\Scripts\python.exe -m latentmas_experiments.inspect_model --model Qwen/Qwen3-0.6B --backend directml
```

Önemli flag'ler:

- `--model`: Hugging Face model kimliği
- `--backend`: `directml` veya `cpu`
- `--prompt`: Smoke-test prompt'u

### 2. Forward-pass analizi

```powershell
.\.venv-directml\Scripts\python.exe -m latentmas_experiments.analyze_forward --model Qwen/Qwen3-0.6B --prompt "What is 17 multiplied by 23?" --output experiments/qwen3-0.6b/forward-pass-001
```

Hidden state, KV-cache ve katman/token istatistiklerini CSV olarak kaydeder.

### 3. Alignment matrisi

Resmî repo formülü:

$$
W_a=(W_{out}^{T}W_{out}+\lambda I)^{-1}W_{out}^{T}W_{in}
$$

```powershell
.\.venv-directml\Scripts\python.exe -m latentmas_experiments.compute_alignment --model Qwen/Qwen3-0.6B --backend directml --model-dtype float16 --formula official --ridge-lambda 1e-5 --chunk-size 4096 --output experiments/qwen3-0.6b/alignment-official-001
```

Makale formülü explicit $1/\beta$ içerir:

$$
W_a=\frac{1}{\beta}(W_{out}^{T}W_{out}+\lambda I)^{-1}W_{out}^{T}W_{in}
$$

`--formula paper` seçildiğinde $\beta$ bir calibration forward pass ile tahmin edilir.

Alignment flag'leri:

- `--formula`: `official` veya `paper`
- `--model-dtype`: `float16` veya `float32`
- `--ridge-lambda`: Ridge regularization katsayısı
- `--chunk-size`: Vocabulary matrisleri işlenirken kullanılan satır sayısı
- `--prompt`: Yalnızca paper formülünde $\beta$ calibration prompt'u
- `--output`: `alignment_matrix.pt` ve özet CSV klasörü

### 4. Alignment uygulama ve tuning

```powershell
.\.venv-directml\Scripts\python.exe -m latentmas_experiments.apply_alignment --model Qwen/Qwen3-0.6B --backend directml --alignment experiments/qwen3-0.6b/alignment-001/alignment_matrix.pt --output experiments/qwen3-0.6b/alignment-application-001
```

```powershell
.\.venv-directml\Scripts\python.exe -m latentmas_experiments.tune_alignment --model Qwen/Qwen3-0.6B --backend directml --alignment experiments/qwen3-0.6b/alignment-001/alignment_matrix.pt --output experiments/qwen3-0.6b/alignment-tuning-001
```

Tuning, calibration prompt'larından scale adayları üretir ve seçimi ayrı validation prompt'larında yapar. Bu deney official adım-başına norm eşlemenin yerine geçmez; ayrı bir ablation'dır.

### 5. Repository-style latent reasoning

```powershell
.\.venv-directml\Scripts\python.exe -m latentmas_experiments.run_latent_reasoning --model Qwen/Qwen3-0.6B --backend directml --alignment experiments/qwen3-0.6b/alignment-official-001/alignment_matrix.pt --latent-steps 10 --task-ids algebra-001 --max-answer-tokens 1024 --max-text-reasoning-tokens 1024 --output experiments/qwen3-0.6b/latent-reasoning-example
```

Bu koşu direct, latent+judger ve visible text reasoning sonuçlarını karşılaştırır.

### 6. Kontrollü kurtarma deneyi

```powershell
.\.venv-directml\Scripts\python.exe -u -m latentmas_experiments.run_rescue_experiment --model Qwen/Qwen3-0.6B --backend directml --alignment experiments/qwen3-0.6b/alignment-official-001/alignment_matrix.pt --task-ids algebra-001 --step-sweep 1 5 10 --seeds 11 22 33 --phases direct text latent --temperature 0.7 --top-p 0.95 --max-answer-tokens 1024 --max-text-tokens 1024 --output experiments/qwen3-0.6b/rescue-example
```

Flag'ler:

- `--task-ids`: `reasoning_tasks.py` içindeki bir veya daha fazla görev kimliği
- `--step-sweep`: Her expert için latent adım sayıları
- `--seeds`: Sampling seed listesi
- `--phases`: `direct`, `text`, `latent` seçeneklerinin istenen alt kümesi
- `--temperature`: Sampling temperature
- `--top-p`: Nucleus sampling eşiği
- `--max-answer-tokens`: Direct ve judger için runaway güvenlik tavanı
- `--max-text-tokens`: Visible reasoning için runaway güvenlik tavanı
- `--alignment`: Aynı modelden üretilmiş alignment artefact'ı
- `--output`: Deneye özel çıktı klasörü

`run_rescue_experiment` her tamamlanan cevap sonrasında `.partial.csv` checkpoint yazar. Normal bitişte nihai CSV dosyaları ayrıca oluşturulur.

### 7. Tam karşılaştırma analizi

Direct/text sonuçları ile tamamlanmış latent koşuyu birleştirir. Manuel doğruluk etiketleri, yöntem ve görev özetleri ile sade PNG grafikler üretir:

```powershell
.\.venv-directml\Scripts\python.exe -m latentmas_experiments.analyze_full_comparison `
  --base experiments/qwen3-0.6b/full-comparison-001/generation_details.direct-text-and-partial-latent.csv `
  --latent experiments/qwen3-0.6b/full-comparison-001-latent-1-5-10/generation_details.csv `
  --diagnostics experiments/qwen3-0.6b/full-comparison-001-latent-1-5-10/latent_step_statistics.csv `
  --output experiments/qwen3-0.6b/full-comparison-001-analysis
```

Bu script'teki manuel etiketler mevcut altı görev ve kayıtlı seed'ler için denetlenmiştir. Yeni görev veya seed eklendiğinde evaluator da bilinçli biçimde genişletilmelidir.

## Üretilen artefact'lar

Deneye göre aşağıdaki dosyaların bir alt kümesi oluşur:

- `alignment_matrix.pt`: Alignment matrisi ve metadata
- `alignment_summary.csv`: Residual ve matris istatistikleri
- `generation_details.csv`: Ham model cevapları ve yardımcı işaretler
- `accuracy_summary.csv`: Otomatik yardımcı özet; manuel bilimsel değerlendirme yerine geçmez
- `latent_step_statistics.csv`: Norm, std, entropy, cosine ve cache uzunluğu
- `latent_top_tokens.csv`: Her latent adımdaki top-token projeksiyonları
- `run_metadata.csv`: Model, prompt/protokol ve flag değerleri
- `*.partial.csv`: Kesinti durumunda kurtarılabilir ara sonuçlar

Git deposunda nihai ve yorumlanabilir CSV/PNG sonuçları tutulur. Sanal ortam, model ağırlıkları, süreç kimlikleri, çalışma logları, ara checkpoint'ler ve büyük `.pt` tensor artefact'ları `.gitignore` kapsamındadır.

Her deney farklı `--output` klasörüne yazılmalıdır. Var olan bir deney klasörünün üzerine yazmak ham sonuçların kaybolmasına neden olabilir.

## Bilimsel yorumlama ilkeleri

- `PASS`, script'in mekanik olarak tamamlandığını gösterir; hipotezin doğrulandığını göstermez.
- Norm veya varyans uyumu semantik reasoning başarısı değildir.
- Beklenen cevabın metinde geçmesi tek başına doğruluk sayılmaz; ham çözüm okunmalıdır.
- Prompt, seed veya evaluator değişiklikleri yeni deney kimliğiyle kaydedilmelidir.
- Başarısız ve yarım kalan koşular `experiment-log.md` içinde korunmalıdır.
- Küçük örneklerden genel model üstünlüğü sonucu çıkarılmamalıdır.

## Bilinen sınırlamalar

- DirectML bazı operatorleri CPU fallback ile çalıştırabilir.
- DirectML için `torch.inference_mode()` yerine bazı scriptlerde `torch.no_grad()` gerekir.
- 4 GB VRAM, FP16 modellerde yaklaşık 1B–1.5B sınırında framework ve KV-cache payı nedeniyle yetersiz kalabilir.
- Ollama/GGUF modelleri normal API üzerinden hidden state, raw weights, continuous `inputs_embeds` ve katman bazlı KV-cache sunmadığı için bu white-box pipeline'a doğrudan bağlanamaz.
- Qwen tied embeddings kullandığında $W_a$ yaklaşık ölçeklenmiş identity olabilir; bu durumda adım-başına norm eşleme daha belirleyici hâle gelir.
- Resmî LatentMAS sonuçları daha büyük modeller ve daha kapsamlı görev setleri kullanır; bu depo küçük-model mekanizma incelemesidir, birebir benchmark replikasyonu değildir.

## Deney kayıtları

- Ayrıntılı kronoloji: [`experiment-log.md`](experiment-log.md)
- Sunum için seçilmiş bulgular: [`presentation-notes.md`](presentation-notes.md)
- Ek çalışma notları: [`EXPERIMENTS.md`](EXPERIMENTS.md)
- İlk tam karşılaştırma: [`experiments/qwen3-0.6b/full-comparison-001-analysis/analysis.md`](experiments/qwen3-0.6b/full-comparison-001-analysis/analysis.md)

## Lisans ve atıf

Depo yayımlanmadan önce proje lisansı eklenmelidir. Kullanılan modellerin ve makalenin kendi lisansları ayrıca geçerlidir. Makale veya resmî implementasyondan türetilen yöntemler yayımlanırken ilgili çalışma ve repository açıkça atıflanmalıdır.
