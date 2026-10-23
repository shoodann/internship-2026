# LatentMAS Experiments

Güncel CRUXEval-O / Qwen3-4B / 4096 token deneyi: [CRUXEVAL_4B.md](CRUXEVAL_4B.md). Git güncelleme, üç soruluk smoke, 25 soruluk full ve aktivasyon grafikleri bu rehberde. Önceki BBEH akışı [BBEH_4B.md](BBEH_4B.md) içinde korunmaktadır.

> Bu dalın yeni ana akışı, upstream LatentMAS implementasyonuna sabitlenmiş RTX 5090 replikasyonudur. Kurulum, smoke test ve yeni benchmark komutları için [OFFICIAL_RTX5090.md](OFFICIAL_RTX5090.md) belgesini izle. Aşağıdaki white-box bölümü önceki özel deneyleri belgelemek için korunmaktadır.

## Resmî LatentMAS genişletmesi

Yeni runner resmî repodaki model ve yöntem sınıflarını doğrudan kullanır. Yalnızca MATH-500, BBEH, MuSR ve CRUXEval-O veri adaptörleri; otomatik puanlama; zaman/token/VRAM ölçümü ve kesintiden devam desteği eklenmiştir. Upstream kaynak `9a9e4d331eb11430bd9e64754c6b252b06d73031` commit'ine sabitlenir ve `external/LatentMAS` altında değiştirilmeden tutulur.

RTX 5090 için başlangıç:

```bash
python scripts/setup_official_latentmas.py
python -m latentmas_official.run --benchmark math500 --method latent_mas \
  --model Qwen/Qwen3-8B --samples 5 --smoke --latent-steps 10 \
  --latent-space-realign --output experiments/official-smoke/math500-latent
```

Smoke test başarılı olduktan sonra dört benchmark ve üç yöntemdeki 100'er soruluk tam karşılaştırma:

```powershell
.\scripts\run_official_full.ps1
```

Komut kesilirse aynı şekilde yeniden çalıştırılarak kaldığı yerden devam eder. Sonunda kapsam, doğruluk, süre, token ve GPU bellek özetleri `experiments/official-final/reports/` altında otomatik oluşturulur.

# Önceki özel CUDA white-box deneyleri

Bu dal, *Latent Collaboration in Multi-Agent Systems* makalesindeki latent thought generation, input-output alignment ve KV-cache tabanlı çalışma belleği mekanizmalarını NVIDIA CUDA üzerinde incelemek için hazırlanmıştır. Varsayılan hedef tek bir RTX 5090 ve `Qwen/Qwen3-8B` modelidir.

Proje bir üretim inference sistemi değildir. Amaç tensorlara white-box erişmek, makaledeki denklemleri kod düzeyinde sınamak, latent trajectory'leri ölçmek ve olumlu/olumsuz sonuçları yeniden üretilebilir artefact'larla saklamaktır.

## Araştırma kapsamı

- Input embedding, tüm hidden state'ler, logits ve katman bazlı KV-cache çıkarımı
- Ridge-regularized input-output alignment matrisi $W_a$
- Makale formülü ile resmî repo formülünün karşılaştırılması
- Hidden state'in embedding uzayına geri beslenmesi
- Adım-başına L2 norm eşleme ve incremental KV-cache rollout
- Expert → verifier → critic → judger agent zinciri
- Direct, görünür text reasoning ve latent reasoning kontrolleri
- Norm, varyans, entropy, top-token ve hidden cosine tanıları

## Donanım ve model stratejisi

RTX 5090 Blackwell mimarisidir. Bu nedenle CUDA 12.8 veya daha yeni Blackwell destekli bir PyTorch wheel'i kullanılmalıdır. Bu dalda önerilen başlangıç:

- Model: `Qwen/Qwen3-8B`
- Backend: `cuda`
- Model dtype: `bfloat16`
- Alignment çözümü: FP32 CPU
- Tek GPU: `cuda:0`

8B BF16 ağırlıkları kabaca 16 GB yer kaplar; kalan VRAM hidden state, KV-cache ve geçici tensorlar için alan bırakır. 14B BF16 ağırlıkları tek 32 GB kartta teorik olarak sığabilir, fakat white-box ölçümler ek bellek tuttuğu için OOM riski yüksektir. Önce 8B protokolünü doğrula, ardından 14B'yi kısa sequence ve küçük batch ile ayrı deney olarak dene.

Bu kod şu anda modeli tek aygıta `.to(cuda)` ile taşır. İki GPU'lu sistemde otomatik tensor/model parallelism henüz uygulanmamıştır.

## Önceki küçük-model sonucu

DirectML geliştirme aşamasında Qwen3-0.6B ile altı görev ve üç seed üzerinde direct `14/18`, görünür text reasoning `15/18`, latent-1 `11/18`, latent-5 `13/18` ve latent-10 `13/18` doğru cevap üretildi. Bu yalnızca küçük model için bir baseline'dır; 8B CUDA sonuçları ayrı deney kimliğiyle kaydedilmelidir.

![Qwen3-0.6B baseline](experiments/qwen3-0.6b/full-comparison-001-analysis/method_accuracy.png)

## Gereksinimler

- NVIDIA RTX 5090 ve güncel NVIDIA sürücüsü
- Python `>=3.11,<3.13`
- PyTorch CUDA 12.8 wheel'i
- Hugging Face Transformers 4.x
- Model cache'i için yeterli disk alanı

PyTorch wheel'i CUDA runtime kütüphanelerini içerir; yalnızca bu Python deneylerini çalıştırmak için ayrıca tam CUDA Toolkit kurmak genellikle gerekmez. `nvidia-smi` çalışmalı ve sürücü GPU'yu görmelidir.

## Kurulum

Depoyu ve bu dalı klonla:

```powershell
git clone --branch cuda-rtx5090 https://github.com/shoodann/internship-2026.git
cd internship-2026
py -3.12 -m venv .venv-cuda
```

PowerShell aktivasyonu engellense bile sanal ortamın Python executable'ı doğrudan kullanılabilir:

```powershell
.\.venv-cuda\Scripts\python.exe -m pip install --upgrade pip
.\.venv-cuda\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-cuda\Scripts\python.exe -m pip check
```

`requirements.txt`; PyTorch 2.9.1 CUDA 12.8 wheel'ini, Transformers, Accelerate, Hugging Face Hub, NumPy, Safetensors, Pillow, pytest ve projeyi editable modda kurar. Yani ayrıca `pip install -e .` çalıştırmak gerekmez.

Linux karşılığı:

```bash
python3.12 -m venv .venv-cuda
.venv-cuda/bin/python -m pip install --upgrade pip
.venv-cuda/bin/python -m pip install -r requirements.txt
.venv-cuda/bin/python -m pip check
```

CUDA kurulumunu doğrula:

```powershell
.\.venv-cuda\Scripts\python.exe -c "import torch; print('torch:', torch.__version__); print('cuda runtime:', torch.version.cuda); print('available:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); print('bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

Beklenen kritik değerler `available: True`, GPU adında `RTX 5090` ve `bf16: True` olmasıdır.

## Model indirme

Scriptler bilimsel tekrar üretilebilirlik için `local_files_only=True` kullanır. Modeli deneyden önce indir:

```powershell
$env:HF_HUB_DISABLE_XET = "1"
.\.venv-cuda\Scripts\hf.exe download Qwen/Qwen3-8B --max-workers 4
```

Varsayılan Windows cache konumu `C:\Users\<kullanıcı>\.cache\huggingface\hub` dizinidir. Model ağırlıkları Git deposuna eklenmez.

## Kurulumu uçtan uca doğrulama

Model indirildikten sonra şu tek komutla ortamı doğrula:

```powershell
.\.venv-cuda\Scripts\python.exe scripts\verify_setup.py
```

Linux:

```bash
.venv-cuda/bin/python scripts/verify_setup.py
```

Script aşağıdakileri birbirinden bağımsız `PASS`, `WARN` veya `FAIL` olarak raporlar:

- Desteklenen Python sürümü ve doğru sanal ortam executable'ı
- Gerekli Python paketleri ve sürümleri
- `nvidia-smi`, NVIDIA sürücüsü ve görünen GPU
- PyTorch CUDA erişimi ve CUDA runtime 12.8+
- RTX 5090 algılama, toplam VRAM ve BF16 desteği
- Qwen3-8B'nin yerel Hugging Face cache'inden yüklenmesi
- GPU üzerinde gerçek bir forward pass
- Logits, tüm hidden state'ler ve katman bazlı KV-cache erişimi

En az bir `FAIL` varsa script exit code `1` döndürür ve deneylere başlanmamalıdır. Yalnızca hızlı sistem kontrolü istenirse büyük modeli yüklemeden çalıştırılabilir:

```powershell
.\.venv-cuda\Scripts\python.exe scripts\verify_setup.py --skip-model-test
```

Başka bir model sınanacaksa `--model HuggingFace/model-id` verilebilir.

## Proje yapısı

```text
src/latentmas_experiments/
  artifacts.py                CSV yazma yardımcıları
  inspect_model.py            CUDA white-box smoke test
  analyze_forward.py          Forward-pass tensor ve istatistik analizi
  compute_alignment.py        Paper/official alignment matrisi hesabı
  apply_alignment.py          Alignment öncesi/sonrası dağılım analizi
  tune_alignment.py           Global scale calibration deneyi
  run_latent_reasoning.py     Tek görevli repository-style karşılaştırma
  run_rescue_experiment.py    Seed/step/expert kontrollü tam deney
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

Modelin VRAM'e sığdığını ve hidden state/KV-cache tensorlarının erişilebilir olduğunu doğrular:

```powershell
.\.venv-cuda\Scripts\python.exe -m latentmas_experiments.inspect_model --model Qwen/Qwen3-8B --backend cuda
```

### 2. Forward-pass analizi

```powershell
.\.venv-cuda\Scripts\python.exe -m latentmas_experiments.analyze_forward --model Qwen/Qwen3-8B --backend cuda --prompt "What is 17 multiplied by 23?" --output experiments/qwen3-8b/forward-pass-001
```

Hidden state, KV-cache ve katman/token istatistiklerini CSV olarak kaydeder.

### 3. Alignment matrisi

Resmî repo formülü:

$$
W_a=(W_{out}^{T}W_{out}+\lambda I)^{-1}W_{out}^{T}W_{in}
$$

```powershell
.\.venv-cuda\Scripts\python.exe -m latentmas_experiments.compute_alignment --model Qwen/Qwen3-8B --backend cuda --model-dtype bfloat16 --formula official --ridge-lambda 1e-5 --chunk-size 4096 --output experiments/qwen3-8b/alignment-official-001
```

Makale formülü explicit $1/\beta$ içerir:

$$
W_a=\frac{1}{\beta}(W_{out}^{T}W_{out}+\lambda I)^{-1}W_{out}^{T}W_{in}
$$

`--formula paper` seçildiğinde $\beta$ bir calibration forward pass ile tahmin edilir. Model dtype seçenekleri `bfloat16`, `float16` ve `float32`'dir. Ridge sistemi model dtype'ından bağımsız olarak FP32 çözülür.

### 4. Alignment uygulama ve tuning

```powershell
.\.venv-cuda\Scripts\python.exe -m latentmas_experiments.apply_alignment --model Qwen/Qwen3-8B --backend cuda --alignment experiments/qwen3-8b/alignment-official-001/alignment_matrix.pt --output experiments/qwen3-8b/alignment-application-001
```

```powershell
.\.venv-cuda\Scripts\python.exe -m latentmas_experiments.tune_alignment --model Qwen/Qwen3-8B --backend cuda --alignment experiments/qwen3-8b/alignment-official-001/alignment_matrix.pt --output experiments/qwen3-8b/alignment-tuning-001
```

Tuning, calibration prompt'larından scale adayları üretir ve seçimi ayrı validation prompt'larında yapar. Official adım-başına norm eşlemenin yerine geçmez; ayrı bir ablation'dır.

### 5. Repository-style latent reasoning

```powershell
.\.venv-cuda\Scripts\python.exe -m latentmas_experiments.run_latent_reasoning --model Qwen/Qwen3-8B --backend cuda --model-dtype bfloat16 --alignment experiments/qwen3-8b/alignment-official-001/alignment_matrix.pt --latent-steps 10 --task-ids algebra-001 --max-answer-tokens 1024 --max-text-reasoning-tokens 1024 --output experiments/qwen3-8b/latent-reasoning-001
```

Bu koşu direct, latent+judger ve visible text reasoning sonuçlarını karşılaştırır.

### 6. Kontrollü zor görev deneyi

Varsayılan koşu, benchmark ailelerinden esinlenilerek yeniden yazılmış 10 zor görevi direct, visible text ve latent-0/1/5/10 koşullarında birer kez çalıştırır. Greedy decoding (`temperature=0`) kullandığı için seed bir deney ekseni değildir; yalnızca geriye dönük CLI uyumluluğu ve yeniden üretilebilirlik metadata'sı olarak tek değer tutulur.

```powershell
.\.venv-cuda\Scripts\python.exe -u -m latentmas_experiments.run_rescue_experiment --model Qwen/Qwen3-8B --backend cuda --alignment experiments/qwen3-8b/alignment-official-001/alignment_matrix.pt --step-sweep 0 1 5 10 --phases direct text latent --temperature 0 --max-answer-tokens 1024 --max-text-tokens 1024 --output experiments/qwen3-8b/hard-suite-001
```

Önce kısa pilot istenirse aynı komuta `--task-ids hard-crt-001` eklenir. Her tamamlanan cevap sonrasında `.partial.csv` checkpoint yazılır. Zor suite; [MATH](https://github.com/hendrycks/math) yarışma matematiği kapsamı ile [BIG-Bench multistep arithmetic](https://github.com/google/BIG-bench/tree/main/bigbench/benchmark_tasks/multistep_arithmetic) yaklaşımını örnek alır, fakat sorular bu proje için yeniden yazılmıştır ve benchmark kayıtlarının doğrudan kopyası değildir.

Önemli flag'ler:

- `--model`: Model kimliği; alignment dosyası mutlaka aynı modele ait olmalı
- `--backend`: `cuda` veya `cpu`
- `--task-ids`: `reasoning_tasks.py` içindeki görevler
- `--step-sweep`: Her expert için latent adım sayıları
- `--seeds`: Yalnızca açıkça tekrarlı stochastic çalışma yapılacaksa genişletilen sampling seed listesi; varsayılan tek değerdir
- `--phases`: `direct`, `text`, `latent` koşullarının alt kümesi
- `--temperature`, `--top-p`: Sampling parametreleri; `temperature=0` deterministik greedy decoding seçer
- `--max-answer-tokens`, `--max-text-tokens`: Runaway güvenlik tavanları
- `--output`: Yeni ve benzersiz deney klasörü

`latent-0`, üç expert'in prompt forward-pass'lerini ve KV-cache aktarımını korur fakat aligned latent vektör eklemez. Bu kontrol sayesinde `latent-1 - latent-0` farkı, ek bir latent adımın marjinal etkisi olarak yorumlanabilir. Direct koşulu kısa ve doğrudan cevap ister; text koşulu ise görünür çözüm ve doğrulama ister. İki kontrol aynı davranışı teşvik etmez.

## Üretilen artefact'lar

- `alignment_matrix.pt`: Alignment matrisi ve metadata
- `alignment_summary.csv`: Residual ve matris istatistikleri
- `generation_details.csv`: Ham cevap, prompt/latent/output token sayıları, toplam hesaplanan token ve koşul süresi
- `accuracy_summary.csv`: Koşul başına süre, token toplamı, throughput ve otomatik yardımcı başarı özeti; manuel değerlendirme yerine geçmez
- `latent_step_statistics.csv`: Norm, std, entropy, cosine ve cache uzunluğu
- `latent_top_tokens.csv`: Her latent adımdaki top-token projeksiyonları
- `run_metadata.csv`: Model, protokol, UTC başlangıç/bitiş zamanı, model/alignment yükleme süresi ve faz süreleri
- `*.partial.csv`: Kesinti durumunda kurtarılabilir ara sonuçlar

Her deney farklı `--output` klasörüne yazılmalıdır. Model ağırlıkları, sanal ortam, loglar, PID ve geçici checkpoint'ler `.gitignore` kapsamındadır. Nihai alignment `.pt` artefact'ları Git LFS ile taşınır.

## Deney sonuçlarını GitHub'a taşıma

Komutlardaki `--output experiments/qwen3-8b/<deney-kimliği>` klasörü yoksa script tarafından otomatik oluşturulur. Hem önceki Qwen3-0.6B deneylerinin hem de yeni Qwen3-8B deneylerinin nihai CSV, PNG, HTML, Markdown ve alignment `.pt` artefact'ları bu dalda Git tarafından izlenebilir. `.partial.csv`, çalışma logları ve PID dosyaları ise yarım koşuları repoya taşımamak için ignore edilir.

İlk klonda Git LFS'in kurulu olduğunu doğrula:

```powershell
git lfs install
git lfs version
```

Deney tamamlandıktan ve ham cevaplar kontrol edildikten sonra:

```powershell
git add experiments/qwen3-0.6b experiments/qwen3-8b experiment-log.md presentation-notes.md
git status
git commit -m "Add Qwen3-8B experiment results"
git push origin cuda-rtx5090
```

Başka makinede sonuçları almak için:

```powershell
git switch cuda-rtx5090
git pull origin cuda-rtx5090
```

Qwen3-8B için her $4096 \times 4096$ FP32 alignment matrisi yaklaşık 64 MiB'dir. Tek başına GitHub'ın 100 MiB dosya sınırının altında olsa da geçmişi hızla şişirdiği için `experiments/**/*.pt` dosyaları `.gitattributes` üzerinden Git LFS'e yönlendirilir. CSV, PNG, HTML ve Markdown dosyaları normal Git'te kalır.

## Bilimsel yorumlama ilkeleri

- Script'in tamamlanması hipotezin doğrulandığı anlamına gelmez.
- Norm veya varyans uyumu semantik reasoning başarısı değildir.
- Beklenen cevabın metinde geçmesi tek başına doğruluk sayılmaz; ham çözüm okunmalıdır.
- Prompt, seed, model veya evaluator değişiklikleri yeni deney kimliğiyle kaydedilmelidir.
- 0.6B ve 8B sonuçları aynı tabloda karşılaştırılırken model ölçeği bağımsız değişken olarak açıkça belirtilmelidir.
- Başarısız ve yarım kalan koşular deney günlüğünde korunmalıdır.

## Bilinen sınırlamalar

- Tek-GPU yükleme kullanılır; çoklu 5090 model parallelism henüz yoktur.
- Forward analizi tüm hidden state'leri istediği için normal generation'dan daha fazla VRAM tüketir.
- Qwen tied embeddings kullandığında $W_a$ yaklaşık ölçeklenmiş identity olabilir; adım-başına norm eşleme daha belirleyici hâle gelebilir.
- Ollama/GGUF normal API üzerinden raw weights, continuous `inputs_embeds` ve katman bazlı KV-cache vermediği için bu white-box pipeline'a doğrudan bağlanamaz.
- 14B ve üzeri modeller için sequence uzunluğu, KV-cache ve saklanan hidden state miktarı ayrıca kontrol edilmelidir.

## Deney kayıtları

- Ayrıntılı kronoloji: [`experiment-log.md`](experiment-log.md)
- Sunum için seçilmiş bulgular: [`presentation-notes.md`](presentation-notes.md)
- Ek çalışma notları: [`EXPERIMENTS.md`](EXPERIMENTS.md)
- İlk 0.6B karşılaştırması: [`experiments/qwen3-0.6b/full-comparison-001-analysis/analysis.md`](experiments/qwen3-0.6b/full-comparison-001-analysis/analysis.md)

Kendime not:

En son burada kalındı:

(base) PS C:\Users\PC_7467\Desktop\LatCom\internship-2026> .\.venv-cuda\Scripts\hf.exe download Qwen/Qwen3-8B --max-workers 1
Fetching 15 files:   0%|                                                                                    | 0/15 [00:00<?, ?it/s]C:\Users\PC_7467\Desktop\LatCom\internship-2026\.venv-cuda\Lib\site-packages\huggingface_hub\file_download.py:143: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in C:\Users\PC_7467\.cache\huggingface\hub\models--Qwen--Qwen3-8B. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
Symlink not supported. Copying file from C:\Users\PC_7467\.cache\huggingface\hub\models--Qwen--Qwen3-8B\blobs\6634c8cc3133b3848ec74b9f275acaaa1ea618ab to C:\Users\PC_7467\.cache\huggingface\hub\models--Qwen--Qwen3-8B\snapshots\b968826d9c46dd6066d109eabc6255188de91218\LICENSE
Fetching 15 files:  13%|██████████▏                                                                 | 2/15 [00:00<00:01,  9.17it/s]Downloading 'model-00001-of-00005.safetensors' to 'C:\Users\PC_7467\.cache\huggingface\hub\models--Qwen--Qwen3-8B\blobs\31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f.incomplete' (resume from 283115520/3996250744)
Xet Storage is enabled for this repo, but the 'hf_xet' package is not installed. Falling back to regular HTTP download. For better performance, install the package with: `pip install huggingface_hub[hf_xet]` or `pip install hf_xet`
model-00001-of-00005.safetensors: 100%|███████████████████████████████████████████████████████| 4.00G/4.00G [07:31<00:00, 8.23MB/s]
Download complete. Moving file to C:\Users\PC_7467\.cache\huggingface\hub\models--Qwen--Qwen3-8B\blobs\31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f
Symlink not supported. Moving file from C:\Users\PC_7467\.cache\huggingface\hub\models--Qwen--Qwen3-8B\blobs\31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f to C:\Users\PC_7467\.cache\huggingface\hub\models--Qwen--Qwen3-8B\snapshots\b968826d9c46dd6066d109eabc6255188de91218\model-00001-of-00005.safetensors
Fetching 15 files:  47%|███████████████████████████████████▍                                        | 7/15 [07:32<08:36, 64.60s/it]Downloading 'model-00002-of-00005.safetensors' to 'C:\Users\PC_7467\.cache\huggingface\hub\models--Qwen--Qwen3-8B\blobs\5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282.incomplete' (resume from 230686720/3993160032)
Xet Storage is enabled for this repo, but the 'hf_xet' package is not installed. Falling back to regular HTTP download. For better performance, install the package with: `pip install huggingface_hub[hf_xet]` or `pip install hf_xet`
model-00002-of-00005.safetensors: 100%|███████████████████████████████████████████████████████| 3.99G/3.99G [07:58<00:00, 7.86MB/s]
Download complete. Moving file to C:\Users\PC_7467\.cache\huggingface\hub\models--Qwen--Qwen3-8B\blobs\5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282
Symlink not supported. Moving file from C:\Users\PC_7467\.cache\huggingface\hub\models--Qwen--Qwen3-8B\blobs\5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282 to C:\Users\PC_7467\.cache\huggingface\hub\models--Qwen--Qwen3-8B\snapshots\b968826d9c46dd6066d109eabc6255188de91218\model-00002-of-00005.safetensors
Fetching 15 files:  53%|████████████████████████████████████████                                   | 8/15 [15:31<13:34, 116.43s/it]Downloading 'model-00003-of-00005.safetensors' to 'C:\Users\PC_7467\.cache\huggingface\hub\models--Qwen--Qwen3-8B\blobs\c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836.incomplete' (resume from 241172480/3959604768)
Xet Storage is enabled for this repo, but the 'hf_xet' package is not installed. Falling back to regular HTTP download. For better performance, install the package with: `pip install huggingface_hub[hf_xet]` or `pip install hf_xet`

model-00003-of-00005.safetensors:  77%|██████████████████████████████████████████▏            | 3.04G/3.96G [05:49<01:51, 8.21MB/s]

Tekrardan "(base) PS C:\Users\PC_7467\Desktop\LatCom\internship-2026> .\.venv-cuda\Scripts\hf.exe download Qwen/Qwen3-8B --max-workers 1" komutunun çalıştırılması gerek. Sonra kaldığın yerden devam edebilirsin. 
