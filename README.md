# RTX 5090 / WSL — karma benchmark

Ana deney: Qwen3-4B BF16, CRUXEval-O + ZebraLogic + GT Bench, 200'er soru (600 toplam).

## Güncel yöntem

| Koşul | Motor | Aktarım |
|---|---|---|
| Baseline | vLLM | Tek ajan, planla/kontrol et/iyileştir/cevapla |
| TextMAS | vLLM | Planner → Critic → Refiner → Solver, metin |
| LatentMAS ON | HF | Native katman KV; son solver thinking açık |
| LatentMAS Direct | HF | Aynı native KV hazırlığı; son solver thinking kapalı |

Latent planner/critic/refiner ajan başına 30, toplam 90 adım kullanır. İki final aynı hazırlığı paylaşır; cache her final için izole edilir. Metin ajanlarında 4096 thinking +1024 cevap, direct finalde yalnız 1024 cevap tokenı. HF latent son solver da HF'de kalır; vLLM'ye KV veya embedding taşınmaz. Bölümler ayrı süreçlerde, sırayla çalışır. vLLM text bölümünde temsil örneklemek için HF ağırlık kopyası hâlâ bellektedir; saf vLLM bellek maliyeti değildir.

Bu düzen native-KV mekanizmasını korur. HF ve vLLM farklı motorlar olduğu için yöntemler arasındaki süre farkı yalnız iletişim biçiminin etkisi diye sunulamaz. Eski embedding-replay sonuçları ayrı deneydir; silinmez, native-KV sonuçlarıyla birleştirilmez.

## Kurulum / kontrol

WSL mevcut olmalı. Mevcut Linux ortamını kontrol et:

```bash
git switch main
git pull --ff-only origin main
bash scripts/mixed_wsl.sh check
```

Her kontrol PASS/FAIL ve FIX yönlendirmesi basar. `.venv-wsl` varsa otomatik seçilir. Eksikleri belirtilen komutlarla düzelt. Sistem sürücüsü veya WSL otomatik kurulmaz. Bağımlılıklar `requirements-wsl.txt` içindedir; eski Windows ortamını kullanma.

## GPU doğrulaması

Eski üç smoke kaydı mevcutsa:

```bash
unset VLLM_ALLOW_INSECURE_SERIALIZATION
bash scripts/mixed_wsl.sh performance experiments/readiness/20261119T100100Z-8040
```

Bu komut eski kayıtları tarihsel olarak doğrular; **güncel 30-adımlık HF/native-KV latent çifti için 9 soruluk yeni GPU smoke** yapar. Ardından vLLM performans taraması yalnız baseline/TextMAS için çalışır: dört profil × iki tekrar × üç soru, kazanan dokuz soruda doğrulanır. Eski replay başarısı native-KV doğrulaması yerine geçmez. Performans taraması kesilirse yeniden başlar, kaldığı yerden devam etmez.

Eski kayıtlar yoksa:

```bash
bash scripts/mixed_wsl.sh ready
```

Bu kapsamlı yol ayrıca tanısal HF/replay ve vLLM/replay smoke'larını da çalıştırır; bunlar ana full'ün latent aktarım yolu değildir. Sonuçta READY bekle; alt koşunun `[4/4]` mesajı yeterli değil.

## Full

Ön doğrulamayı açıkça atlayarak doğrudan full başlatmak için:

```bash
git pull --ff-only origin main
bash scripts/mixed_wsl.sh full --skip-validation
```

Bu seçenek READY/performance receipt şartlarını atlar; vLLM text için graphs/prefill2048 kullanır, latent yine HF/native-KV'dir. Manifest `validation_status=skipped_by_user` taşır; çıktı adları `unvalidated` içerir. Kaynak/hash, context, CUDA/BF16, çalışma anı bellek ve sonuç bütünlük kontrolleri korunur. Aynı override komutuyla resume edilir. Bu bir smoke çalıştırmaz, doğrudan 600 soruya başlar.

```bash
bash scripts/mixed_wsl.sh full
```

Önce vLLM baseline/TextMAS, sonra ayrı süreçte HF/native-KV latent ON/OFF çalışır. İlk bölüm kapanmadan ikinci açılmaz. 600 soru ×4 =2400 cevap. Seçilmiş vLLM profilini otomatik kullanır. Aynı full komutuyla kesinti sonrası tamamlanmış kayıtlar atlanır; değişen kod/ayar eski klasöre resume edilmez.

İki çıktı klasörü oluşturulur:

- `experiments/mixed600-v1-vllm-text-full-PROFIL-s30-think4096-answer1024`
- `experiments/mixed600-v1-hf-kv-latent-full-s30-think4096-answer1024`

İkisini birlikte paylaş. Sonuçlar otomatik kaydedilir, otomatik push yok. Model/venv/cache'i Git'e ekleme. Native HF yolu için yeni GPU doğrulaması geçmeden full açılmaz; eski READY değişen kodla geçersizdir.

## Ölçümler ve belgeler

Her bölüm manifest, soru/ajan cevapları, gerçek token ID'leri, thinking/answer bütçeleri, zorunlu geçiş, TTFT, süreler, GPU telemetrisi ve FP32 temsiller kaydeder. Yayımlanmış cevap anahtarı `data/mixed600-v1-answers.json`; yeni kayıtlarda `verified_gold`. Cevaplar model prompt'una verilmez. Accuracy ayrıca değerlendirilir.

- [Son tamamlanan replay performans deneyi](PERFORMANCE_RESULTS_20261119.md) — yeni native-KV düzeninin sonucu değildir.
- [WSL serialization ve darboğaz incelemesi](WSL_DIAGNOSTICS_20261119.md)
- [Ayrıntılı önceki hibrit/replay protokolü](WSL_MIXED_README.md) — tarihsel ve tanısal ayrıntılar.
- [Performans inceleme planı](PERFORMANCE_REVIEW_README.md)

58 CPU testi geçti. Yeni split full ve named-worker kapanışı bu makinede GPU üzerinde çalıştırılmadı; yukarıdaki GPU doğrulaması gerekir.
