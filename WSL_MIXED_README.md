# WSL / RTX 5090: 4B karma benchmark ve hibrit vLLM

Yeni akış `latentmas_hybrid` paketidir. Eski `latentmas_official` runner ve sonuçları değişmedi. Bu sürüm GPU üzerinde henüz doğrulanmadı: CPU testlerinin geçmesi smoke yerine geçmez. Full koşuya aşağıdaki smoke kontrollerinden sonra geç.

## En kısa kullanım: mevcut WSL içinde kontrol → hazırla → full

**WSL zaten var. Yeniden kurmayacağız.** WSL terminalinde güncel repo klasörünü aç:

```bash
git status --short
git pull --ff-only origin main
bash scripts/mixed_wsl.sh check
```

Bu komut kurulum yapmaz. Mevcut `.venv-wsl` varsa otomatik seçer; her adımı `PASS`/`FAIL`, hata ve `FIX` komutuyla gösterir. Logların tam yolu terminalde çıkar. Eksik paket/model/upstream varsa yalnız ilgili FIX adımını uygula ve aynı kontrolü yeniden çalıştır. Python/venv yoksa aşağıdaki kurulum bölümünü kullan; driver/sistem yetkisi sorunu için yöneticine danış. Sudo, sistem güncellemesi veya ortamın silinmesi otomatik yapılmaz.

Tüm ön kontroller geçince:

```bash
bash scripts/mixed_wsl.sh ready
```

Bu, ön kontrolleri yeniden yapar ve **HF/KV, HF/replay, vLLM/replay gerçek GPU smoke'larının üçünü** sırayla çalıştırır. Model yükleme ve 9 soru×4 koşul×3 yol nedeniyle zaman alır; ilerlemeyi izlemek için her logun `tail -f` komutu yazdırılır. Final token kotası 4096 ve latent adımlar20 kalır. GPU smoke başına 6 saat güvenlik zaman aşımı vardır; aşılırsa FAIL olur, full açılmaz. Herhangi bir FAIL'de tam hata ve önerilen işlem gösterilir. Başarılıysa `READY` ve full komutu yazılır:

```bash
bash scripts/mixed_wsl.sh full
```

Full komutu ancak **aynı Python/paketler/GPU-sürücü/kod/veri/upstream** ve değişmemiş doğrulanmış smoke dosyaları için çalışır. Bu kontrol doğrudan `python -m latentmas_hybrid.run` full çağrısında da vardır. Sadece ön kontrolün PASS olması full yetkisi vermez. Ortam/kod değişirse `ready` tekrar gerekir. Tamamlanan yeni kontrol başarısızsa eski READY belgesi kullanılamaz. Hazır belgesi `experiments/readiness/ready.json`, adım raporları ve loglar `experiments/readiness/OTURUM/` içindedir.

### Kontrol kapsamı

| Adım | Ne doğrulanır? | FAIL halinde |
|---|---|---|
| Ortam | Linux, Python3.12, ayrı venv | Var olan WSL'de `.venv-wsl` oluştur/etkinleştir |
| Git/LFS | Komutlar kullanılabilir | WSL içinde Git LFS kurulumu/aktivasyonu; gerekirse yönetici |
| Paketler | Sabit vLLM/Transformers, `pip check` | `python -m pip install -r requirements-wsl.txt` |
| GPU | nvidia-smi ve gereken telemetri alanları | WSL GPU/Windows driver erişimini incele |
| CUDA | Tek görünür GPU, BF16 allocation, matmul, finite sonuç | CUDA logunu paylaş; körlemesine driver değiştirme |
| vLLM | Import ve prompt-embedding API | Paket uyumunu düzelt; gerçek engine ayrıca smoke'da sınanır |
| Resmî kod | Doğru commit, izlenen kaynaklarda değişiklik yok | `python scripts/setup_official_latentmas.py`; yerel editleri koru |
| Dataset | Hash, 600+9, 200'er, ID ayrılığı | Sabit paketi geri getir; kasti değişikliği kaybetme |
| Model | Tam shard'lar, config/tokenizer, thinking açık/kapalı template | Eksik model için gösterilen `hf download` komutu |
| Context | 600 sorunun muhafazakâr giriş+çıktı bütçesi | Uzunluk raporunu paylaş; sessiz soru eleme yok |
| Disk | Yazma/okuma, sonuçlar için en az8GiB | Alan aç veya writable Linux checkout seç |
| CPU testleri | Prompt, sampling, cache izolasyonu, gate regresyonları | Test logunu incele/paylaş |
| Gerçek smoke | Üç backend/conditioning yolunda model ve generation | İlk başarısız yolun tam logu; full bloke |
| Artefact | Aynı soru/gold, token/TTFT, FP32 trajectory, shared-prep | Eksik/bozuk kaydı veya kodu düzelt |
| Telemetri | Kullanılabilir GPU kayıtları, smoke resident kullanım≤26GiB | Başka GPU işleri/bellek baskısını incele; otomatik limit değişmez |

PASS, **altyapının ve kayıtların doğrulanmasıdır**, cevapların doğru olduğu veya600 soruda hiç hata olmayacağı garantisi değildir. Yanıt doğruluğu manuel değerlendirilecek. Token tavanına ulaşma WARN'dür, tek başına altyapı FAIL'i değil. nvidia-smi2s örnekleri aradaki kısa bellek zirvelerini kaçırabilir;26GiB kontrolü hard cap değildir. Değişken dış GPU yükü bir READY belgesinin gelecekte bütün kaynak koşullarını sabitlemesini engeller. Full'da OOM/context/kernel hataları yine kaydedilip koşu durdurulur.

## Deney kararı

- Qwen3-4B, BF16 inference; model revision kodda sabit. Quantization yok.
- CRUXEval-O, ZebraLogicBench grid_mode, GT Bench adjacency-list: yayımlanmış sorulardan 200'er, toplam 600. Yeni soru üretilmez. Smoke için ayrı 3'er, toplam 9 soru; final kümesiyle kesişmez.
- Dört koşul: baseline, TextMAS, LatentMAS, LatentMAS Direct. Metin çağrısı başına 4096 token; ara ajan başına sabit 20 latent adım; batch1. Erken latent durdurma yok.
- Bir soruda HF Planner → Critic → Refiner yalnız bir kez hesaplanır. Aynı hazırlık thinking açık Solver ve kapalı Direct Solver'a sırayla gider. Final RNG seed'leri ayrı ve soru/koşul/role göre deterministiktir. Solver sonucu diğerine verilmez.
- Tüm temsiller FP32 kaydedilir. Text tokenlarından ajan başına en fazla 64 input embedding örneklenir; gerçek token ID'lerinin tamamı saklanır. Text hidden-state örnekleri, istenirse deney bittikten sonra ayrı offline komutla hesaplanır. Çıktı üretimi tekrar edilmez.

## HF ve vLLM farkı (önemli)

Latent hazırlık her iki backend'de de sabit upstream HF modelinin alignment ve latent döngüsünü kullanır. Final için iki conditioning yolu vardır:

| Yol | İşlem |
|---|---|
| `hf kv` | Hazırlıktaki tüm katmanların KV'si kopyalanır, final prompt'u ardından işlenir. Her solver ayrı kopya alır. |
| `hf replay` | Önceki prompt embedding'leri + latent vektörler, final user mesajının başına yerleştirilir. HF yeniden prefill yapar. |
| `vllm replay` | Aynı embedding yerleştirme politikasıyla vLLM kendi KV'sini hesaplar ve final metni üretir. |

Replay yerleşimi sabit resmî repo vLLM yolunu izler; HF KV yoluyla birebir aynı dizilim değildir. Bu nedenle önce `hf kv` ↔ `hf replay` aktarım etkisini, sonra `hf replay` ↔ `vllm replay` backend etkisini karşılaştır. Aynı prompt/seed, farklı kernel ve sampling implementasyonlarında birebir cevap garantisi değildir. Yeni kısa system-role prompt'ları ve görev sözleşmeleri de sürümlü bir uyarlamadır; eski genel Qwen prompt'larıyla aynı deney diye raporlama.

Hibritte iki 4B ağırlık kopyası bulunur. vLLM rezervasyonu varsayılan toplam VRAM'in %45'i; kalan alanda HF çalışır. `HF reserved + vLLM reservation <= 26 GiB` başlangıç kontrolüdür, bütün sistem için hard cap değildir. Windows/WSL, driver ve diğer süreçler ayrıca pay kullanır. Yetersiz bellek/context halinde hata verilir, sessiz CPU fallback veya truncation yoktur.

vLLM prefix caching kapalı; her istek yeniden prefill olur. Chunked prefill açık; eager execution açık (CUDA graph warmup/rezervasyon etkisini ilk pilotta dışarıda tutar). Bu sürüm maksimum throughput iddiası değil, ölçülebilir batch1 pilotudur. GPU utilization'ın %100 olması başarı koşulu değildir.

## 1. Windows'ta repo güncelle

Çalışan deneyi durdurmadan aynı checkout'u değiştirme. PowerShell:

```powershell
git status --short
git lfs install --local
git fetch origin
git switch main
git pull --ff-only origin main
wsl --list --verbose
```

WSL dağıtımının VERSION sütunu 2 olmalı. Yerel değişiklik/hata varsa reset veya force kullanma; çıktıyı paylaş.

## 2. WSL terminalinde ayrı kurulum

Windows `.venv-cuda` WSL'de kullanılmaz. Mümkünse repo ve model cache'i Linux dosya sisteminde olsun; `/mnt/c` ağır I/O için daha yavaş olabilir. Mevcut repoya geç veya yeni Linux checkout'u aç:

```bash
git clone --branch main https://github.com/shoodann/internship-2026.git ~/internship-2026-wsl
cd ~/internship-2026-wsl
git lfs install --local
nvidia-smi
python3.12 -m venv .venv-wsl
source .venv-wsl/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-wsl.txt
python -m pip check
python scripts/setup_official_latentmas.py
python -c "import torch,vllm; print(torch.__version__, vllm.__version__); print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

CUDA ve BF16 sonucu True olmalı. Python3.12/venv veya WSL GPU erişimi eksikse dur; kısıtlı makinede otomatik sudo, driver veya sistem paket kurulumu yapmıyoruz. WSL içine ayrıca Linux NVIDIA ekran sürücüsü kurma. Kurulum `vllm==0.11.2` ile uyumlu PyTorch'u getirir; eski `requirements.txt` bunu bozabileceğinden **bu ortamda onu kurma**. HF ve vLLM pilotları aynı WSL ortamını kullanır.

Model ilk inference komutunda, veri ise aşağıdaki prepare komutunda indirilir. Cache standart HF cache'idir; istenirse bu terminalde `export HF_HOME="$HOME/.cache/huggingface"` ayarla. Model indirmesini önceden yapmak için:

```bash
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --max-workers 4
```

## 3. CPU testleri ve değişmez soru paketi

```bash
python -m unittest discover -s tests -p test_hybrid_protocol.py -v
# Repo ile frozen paket gelmediyse yalnız bir kez:
test -f data/mixed600-v1.json || python -m latentmas_hybrid.data --output data/mixed600-v1.json
```

Paket mevcutsa yeniden üretme; komut kasıtlı olarak üzerine yazmaz. Kaynak revision'ları, seçilmiş sorular ve hash kaydedilir. ZebraLogic, boyuta; GT Bench, görev×graf yapısına göre dengeli seçilir. GT'nin aynı graf/görev/query tekrarları elenir; farklı gösterimleri aynı soru diye çoğaltılmaz. Hazır GT örnek havuzu 440 instance'tır; büyük benchmark'ın tamamını temsil ettiğini iddia etme. GT verisi GTA yazarlarına atıflı CC BY 4.0 kaynağıdır; repo lisansı eklenmedi.

## 4. Üç smoke kontrolü

```bash
bash scripts/run_mixed_wsl.sh smoke hf kv
bash scripts/run_mixed_wsl.sh smoke hf replay
bash scripts/run_mixed_wsl.sh smoke vllm replay
```

Her komut aynı 9 smoke sorusunu dört koşulda çalıştırır. Farklı klasörlere kaydeder. Sonunda `PASS` görmelisin; bu kayıt/pipeline kontrolüdür, cevap doğruluğu kontrolü değildir. Yanıtları, limit uyarılarını, bellek ve süreleri ayrıca inceleyeceğiz. OOM, prompt-embedding API hatası, nonfinite değer, eksik TTFT veya kayıp artefact varsa full başlatma. Bu cihazda GPU smoke çalıştırılmadı.

İlk iki smoke aktarım farkını, son ikisi aynı replay yerleşiminde backend farkını gösterir:

```bash
python -m latentmas_hybrid.compare --left experiments/mixed600-v1-hf-kv-smoke --right experiments/mixed600-v1-hf-replay-smoke --output experiments/conditioning-smoke-comparison.json
python -m latentmas_hybrid.compare --left experiments/mixed600-v1-hf-replay-smoke --right experiments/mixed600-v1-vllm-replay-smoke --output experiments/backend-smoke-comparison.json
```

Prompt ve hazırlık hash'leriyle gerçek token/süre farklarını kaydeder. Cevapların aynı olması doğruluk demek değildir. Hazırlık hash'leri farklıysa iki backend'in aynı latent hazırlığı kullandığı varsayılmamalı; nedenini incelemeden tek-faktör karşılaştırması diye raporlama.

## 5. Full — pilotu birlikte değerlendirdikten sonra

Ana hibrit deney:

```bash
bash scripts/run_mixed_wsl.sh full vllm replay
```

HF karşılaştırmasını ayrıca yapmak istersen:

```bash
bash scripts/run_mixed_wsl.sh full hf replay
```

İkisini aynı GPU'da paralel çalıştırma. Full: 600 soru × 4 cevap = 2400 sonuç; latent hazırlık 600 kez, 1200 değil. Ana sonuçları benchmark bazında ayrı, sonra eşit ağırlıklı ortalama raporla. Hızın ne kadar artacağı smoke ölçümünden önce bilinmiyor.

Kesinti sonrası **aynı komutla** devam edilir. Tamamlanmış soru/koşullar atlanır. Bir latent çiftin yalnız ilki kaydedilmişse hazırlık ikinci için yeniden oluşturulur; yeni hash diğer sonuçla aynı olmalı. Her denemenin başarısızlığı `failures.jsonl`'de kalır. Bozuk JSONL veya farklı kod/ayar varsa otomatik onarım/yazma yerine hata verir. Yeni ayar veya kod için yeni `--output` gerekir.

## Ne kaydediliyor?

- `manifest.json`: suite/model revision ve hash, kod hash'i, prompt sürümü, precision, backend, conditioning, sampling ve bütçeler.
- `sessions.jsonl`: UTC session başlangıcı, sürümler, GPU/CUDA/OS; resume geçmişi. WSL shared GPU memory ölçülmüyorsa null ve açıklama.
- `results.jsonl`: soru/gold, ajan prompt'ları, tam gerçek çıktı token ID'leri, decode edilmiş metin, TTFT, EOS/limit, ajan süreleri, allocated/reserved/peak GPU ve CPU RSS, soru zamanları.
- `gpu-SESSION.jsonl`: yaklaşık 2 saniyede bir nvidia-smi utilization, resident bellek, güç ve sıcaklık; sistem-geneli, PyTorch memory ile aynı değil.
- `representations/*.npz`: FP32 raw/matrix/aligned latent vektörler; text ajanı başına en fazla 64 input embedding ve token konumu. İki latent final aynı hazırlık dosyasını paylaşır.
- `alignment-operator.npz`: bir kez hesaplanan matris, hedef norm ve ridge parametresi; yeniden hesaplamadan incelemek için.
- `preparation_id`, hazırlık süresi ve bağımsız final maliyeti: her latent koşulun `elapsed_sec` değeri hazırlık + kendi final aşaması. İkinci koşula bedava hazırlık yazılmaz. İki elapsed toplamı fiziksel oturum süresi değildir.

TTFT ilk model tokenıdır (özel/think tokenı olabilir), ilk anlamlı cevap değildir. Toplam süreye zaten dahildir. Model yükleme/ısınma soru sürelerine dahil değil. Temsil toplama CPU kopyaları süreleri etkiler; sıkıştırma/yazma süresi ayrı tutulur. Ana token metriği gerçek output ID sayısıdır. Ara latent ajanların token çıktısı yoktur; adım ve süreleri vardır. PyTorch allocated/reserved ölçümleri HF/runner sürecine aittir; vLLM worker belleğinin yerine geçmez. Toplam resident kullanım ayrıca nvidia-smi telemetrisinden okunur.

Kayıtlar doğruluğu otomatik iddia etmez: `correct=null`, `pending_manual`. Özellikle CRUXEval whitespace/type ve ZebraLogic tablo eşleşmeleri ham cevaplardan ayrıca denetlenecek. Finali olmayan, tavanlı, bozuk formatlı ve yanlış cevapları ayır; soruları paydadan çıkarma.

## Sonradan analiz

```bash
python -m latentmas_hybrid.analyze --input experiments/mixed600-v1-vllm-replay-full
```

Maliyet JSON özeti ve alignment koordinat/norm ECDF grafiği üretir; accuracy pending kalır. Input embedding ile aligned latent aynı girdi uzayında; raw hidden ile bunları anlamsal kapsama diye doğrudan eşitleme.

Text'in son-katman temsillerini de istiyorsan ana deney bittikten sonra (ayrı HF geçişleri, ekstra GPU hesabı):

```bash
python -m latentmas_hybrid.replay_hidden --input experiments/mixed600-v1-vllm-replay-full
```

Kayıtlı gerçek prompt/token ID'leriyle chunk256 teacher-forcing yapar; üretim örneklemez, ajan başına aynı en fazla64 tokenın son-katman temsilini FP32 kaydeder. Bu, HF ile sonradan yeniden oluşturulmuş temsildir; vLLM'nin iç aktivasyonu diye sunulmaz. İleride ortak PCA/3D ve efektif boyut analizi için veri sağlar; bu sürüm henüz 3D arayüz üretmez. Örnek sayısı ve norm etkileri kontrol edilmeden semantik kapsam sonucu çıkarma.

## Sonuçları paylaşma

Önce dosya boyutlarını kontrol et. Model/cache/venv ekleme. Yeni sonuç klasörünü LFS ile ekle:

```bash
git status --short
git add -- data/mixed600-v1.json experiments/mixed600-v1-vllm-replay-full
git lfs status
git diff --cached --stat
git commit -m "Add mixed 600-question hybrid results"
git push origin main
```

Otomatik push yok. LFS kota/hata varsa dur; force push yapma. Ayrıntılı eski problem listesi `PERFORMANCE_REVIEW_README.md`; bu belge sadece yeni runner'da gerçekten uygulanan akışı anlatır.
