# CRUXEval-O: performans, deney geçerliliği ve iyileştirme planı

Tarih: 7 Kasım 2026. İncelenen çalışma dalı: `cuda-rtx5090`, `5de32be`. Sabit resmî LatentMAS sürümü: `9a9e4d331eb11430bd9e64754c6b252b06d73031`.

**Durum: analiz ve uygulanacak işler listesi. Aşağıdaki çözümler henüz uygulanmadı.** Bu doküman model/backend/prompt ayarlarını değiştirmez. Önceki deney kayıtları korunur; yeni ayarlar eski klasöre resume edilmez.

## Sabit kalacak kararlar

- Benchmark CRUXEval-O: verilen Python fonksiyonunun belirtilen girdide döndürdüğü değeri tahmin etme. Kod yazma benchmarkı değil.
- Dört koşul korunacak: baseline, TextMAS, final reasoning açık LatentMAS ve final reasoning kapalı `latent_mas_direct` ablation'ı.
- Detaylı kayıtlar korunacak. Performans ölçümüne etkileri ayrıca ölçülecek; sessizce kapatılmayacak.
- Resmî HF latent algoritması ana referans. vLLM ve quantization ayrı doğrulanan koşullar olacak.

## 1. Somut bulgular ve kanıt sınırı

Kullanıcının 7 Kasım ZIP'inde baseline 800, TextMAS 586 tamamlanmış soru var. Medyan soru süreleri sırasıyla 48,98 ve 127,71 saniye; bunlar eşlenmiş örneklem karşılaştırması değildir. TextMAS'ta 26 soru 600 saniyeyi aşmış. En uzun tamamlanmış kayıt `sample_754`: 2777,13 saniye; son ajan TTFT'si 616,63 saniye. ZIP'te 5000 saniyelik tamamlanmış soru yok; yarım sorular JSONL'e yazılmadığından bu iddia dışlanamaz.

Baseline maksimum PyTorch `peak_gpu_mb`: 16476,69 MiB; TextMAS: 42724,73 MiB. Yedi TextMAS sorusu 32 GiB'yi aşmış. Uzun GPU CSV'sinde medyan resident bellek 31561 MiB; yaklaşık %67,55 ölçüm 30000 MiB üzerinde. Bu CSV bütün sisteme aittir; soru/ajan duvar saati olmadığı için kesin eşleştirme yapılamaz.

**Güçlü hipotez:** Windows driver sistem belleği fallback'i ve uzun-prefill bellek baskısı. **Henüz ölçülmeyen:** shared GPU memory, RAM/pagefile, PCIe aktarımı, gerçek attention kernel'i ve soru sınırındaki allocator rezervasyonu. Fiziksel kapasite üstü PyTorch tahsisi, resident VRAM miktarıyla aynı ölçüm değildir.

## 2. P0 — Görev prompt'unu açık ve test edilebilir yap

**Yer:** `src/latentmas_official/run.py::_official_args`, `benchmarks.py::load_cruxeval_o`, `external/LatentMAS/prompts.py`, `final_answer.py::install_direct_final`.

**Mevcut durum:** CRUXEval-O `prompt_family="math"` olarak `task="gsm8k"` dalına yönleniyor. Ancak sequential sistem mesajı yalnızca genel Qwen asistan tanımı; modele matematik problemi çözmesi söylenmiyor. Gerçek soru açıkça Python çıktısını tahmin etmesini istiyor. Bu yüzden dal adından hareketle geçmiş koşuları yanlış görev diye ilan etmek doğru değil. Code-generation dalına geçirmek de yanlış olur: o dal fonksiyon yazdırıp Markdown kod bloğu istiyor.

**Eksik:** CRUXEval'e özgü görev sözleşmesi ve rol bazında prompt doğrulaması yok. Eski genel prompt'lar gereksiz plan tekrarı ve çıktı biçimi belirsizliği yaratabilir. Bunların başarıyı ne kadar etkilediği henüz ölçülmedi.

**Çözüm:** upstream dosyalarını değiştirmeyen, CRUXEval-O'ya özel sürümlü prompt adaptörü tasarla. Ortak görev metni: “Verilen fonksiyonun belirtilen girdilerle çağrıldığında döndürdüğü Python değerini tahmin et. Fonksiyonu yeniden yazma. String içeriği, büyük/küçük harf, boşluk, escape karakterleri, tür ve liste sırasını koru.” Return value ile `print`/stdout ayrımını açıkla. Gold/solution hiçbir prompt'a girmez.

Planner yürütme akışını planlar; critic Python semantiği/ara değerleri denetler; refiner düzeltir; final ajan kesin dönüş değerini verir. Reasoning açık final ile direct final aynı görev ve çıktı sözleşmesini paylaşır; direct koşulda metinsel reasoning kapalı kalır. Boxed çıktı biçimi ayrıca karar verilmeden değiştirilmez. Literal `{}` boş dict ve boş cevap birbirine karıştırılmaz.

**Kabul testi:** dört koşulun gerçekten render edilmiş system/user metni ve chat-template son eki kaydedilir; kod yazma talimatı, çoktan seçmeli harf dayatması ve gold sızıntısı olmadığı test edilir. Bool/int/string/list/dict/tuple/escape/boş string örnekleriyle CPU üzerinde prompt testleri yapılır. Thinking ayarı `--think` bayrağından değil gerçek template/prompt'tan doğrulanır. Adaptör resmî yönteme aitmiş gibi sunulmaz; `prompt_version` ve hash manifest'e eklenir.

## 3. P0 — Kullanılmayan TextMAS KV referansını bırak

**Yer:** upstream `methods/text_mas.py::run_batch` içindeki `generated_texts, _`; `models.py::generate_text_batch` dönüş değeri.

**Neden:** `_` normal değişkendir. Önceki ajanın dönen KV'si sonraki generation bitene kadar canlı kalabilir; gereksiz iki cache örtüşmesi oluşur. Bu upstream kaynaklıdır, sorular boyunca sınırsız cache birikimi kanıtı değildir.

**Çözüm:** yalnızca TextMAS metin yolunda kullanılmayan KV'yi hemen serbest bırakan küçük, belgelenmiş adapter uygula. LatentMAS'ın soru içindeki gerekli KV'sine dokunma. Silinmeyen başka referans olup olmadığını ölç. Upstream pin'ini koru.

**Kabul testi:** aynı kısa/uzun sorularda ajan sınırı allocated belleği ve peak düşüşü kontrol edilir; çıktı/görev semantiği değişmemeli. Sampling testlerinde RNG durumu kontrol edilir; farklı sayısal kernel durumunda birebir metin yerine ayrıca açıklama yapılır.

## 4. P0 — Bellek ve zaman tanısını tamamla

**Yer:** `src/latentmas_official/diagnostics.py`, `run.py`, `scripts/run_experiment.ps1`.

**Eksik:** sadece soru peak allocated ve sistem-geneli nvidia-smi var; reserved, soru başı canlı bellek, shared memory ve ajan duvar saati yok. `reset_peak_memory_stats` belleği temizlemez.

**Çözüm:** session ID, UTC zamanları, soru/ajan kimliği, prompt tokenları, gerçek generation tokenları, pre/post allocated/reserved ve bunların peak'leri, cihaz free/total belleği, CPU RSS ve mümkünse Windows per-process dedicated/shared GPU memory kaydet. Shared ölçümü erişilemiyorsa null + neden yaz; resident veya RSS'den türetme. Driver/CUDA/PyTorch/Transformers, model revision, BF16/quantization, attention backend ve cleanup politikası manifest'te olsun.

GPU CSV'si session bazlı korunsun. Input embedding reference dosyası resume'da sessizce değişmesin: session bazlı isim veya değişmez referans kullan. TTFT ilk model tokenıdır, kullanıcıya anlamlı cevabın başlaması olmayabilir; final cevaba kadar süre ayrı tanımlansın. TTFT toplam sürenin içindedir, tekrar eklenmez.

**Kabul testi:** soru/ajan zamanları GPU trace ile eşleşir; yeniden tokenize edilmiş `output_tokens` yerine gerçek `generation_calls.generated_tokens` toplamı maliyet metriği olur. Ölçüm ve dosya yazma maliyeti ayrı görünür.

## 5. P1 — Temizlik ve 26 GiB bütçe pilotu

**Yer:** soru sınırı `run.py::run`; model yüklemeden önce bellek politikası kurulumu.

**Çözüm:** kullanılmayan referanslar bırakıldıktan sonra soru sınırında `gc.collect`/`empty_cache` açık-kapalı pilotu. Her token veya latent ajan arası temizleme yok. `empty_cache` yalnızca boş allocator bloklarını bırakır; canlı KV'yi silmez ve hız garantisi değildir.

26 GB mi 26 GiB mi olduğu açıkça seçilsin. PyTorch allocator limiti toplam cihaz tüketiminin mutlak sınırı değildir; CUDA/ekran/başka süreçlerin payını bütçele. Limit aşılırsa OOM olur, otomatik sığdırma gerçekleşmez. OOM sorusu atlanmaz veya accuracy paydasından çıkarılmaz; failed attempt ve tekrar gerekçesi kaydedilir. NVIDIA program-bazlı no-sysmem-fallback politikası ancak kullanıcı onayıyla uygulanır; sistem genel ayarı sessizce değiştirilmez.

**Kabul testi:** aynı sabit pilotta normal/ters sıra, eşit ısınma ve temizleme politikası; memory drift, hata oranı ve süreler kıyaslanır. Bütün soruların maliyeti eşit olmak zorunda değildir; giriş/çıktı uzunlukları doğal olarak farklıdır.

## 6. P1 — Uzun prefill ve kernel profilini çıkar

**Yer:** upstream `models.py` model yükleme ve HF forward/generate yolları.

**Neden:** TextMAS'ta tek ajan girdisi 9200 tokena ulaşmış. Uzun prefill sırasında geçici attention tensörleri, kernel seçimi ve bellek baskısı etkili olabilir. Gerçek kernel kaydı yok; eager/math fallback kesin neden diye yazılamaz.

**Çözüm:** kısa ve uzun girdide sınırlı PyTorch profiler koşusu; gerçek attention kernel'ini belirle. Donanım/sürücüyle uyumlu SDPA/fused yolu doğrula. BF16, aynı model/prompt/bütçe korunur. İlk aşamada ağır compile veya ek paket kurulumu yerine ölçülmüş darboğaz hedeflenir.

Transformers 4.57.6 generate Qwen3 için desteklendiğinde `logits_to_keep=1` ayarlıyor; TextMAS için eksik ayar olduğu varsayılmasın. Latent doğrudan forward ise ayrı: tüm hidden-state katmanlarını isteme ve kullanılmayan prefill logits hesabı profil edilecek. Optimize edilirse gerekli son hidden state ve KV korunarak küçük sayısal eşdeğerlik testi yapılacak.

**Kabul testi:** bellek zirvesi, prefill/TTFT ve decode token/sn ölçülür; context truncation veya token bütçesi sessizce düşürülmez. Batch1 sabit; batch artırma ancak bellek sorunu çözüldükten sonra ayrı throughput deneyi olur.

## 7. P1 — Resume ve ölçüm geçerliliği

**Yer:** `run.py::_read_completed`, manifest oluşturma ve seed kurulumu.

**Sorun:** resume bitmiş soruları atlar ama RNG state'i yüklemez. Yeni session seed'i tekrar başlatır. Ayrıca yarım JSONL son satırına dayanıklılık yok. Kod/prompt/backend değişiklikleri mevcut manifest karşılaştırmasının tamamında temsil edilmiyor.

**Çözüm:** session geçmişi ve her soru için deterministik seed politikası veya tamamlanan soru sınırına ait RNG checkpoint'i tasarla. Politika değişikliği yeni deney sürümüdür. Manifest'e repo commit/dirty hash, prompt/backend/diagnostics sürümü ekle. Yarım satırda dosyayı otomatik kesmeden hata ve kurtarma önerisi üret; ham dosyayı koru.

**Kabul testi:** kesintisiz ve soru sınırında resume pilotu aynı ID/ayar/RNG düzenine sahip olur; bozuk son satır test edilir; yinelenen ID ve farklı ayar aynı klasöre kabul edilmez. Geçmiş kayıtlar geriye dönük yeniden yazılmaz.

## 8. P2 — vLLM ve quantization ayrı seçenekler

**vLLM:** baseline/TextMAS için backend pilotu yapılabilir. Native Windows yerine desteklenen Linux/WSL ortamı gerekir. Sabit upstream latent vLLM yolu ikinci HF modeliyle rollout yapıp hidden embedding'leri final prompt'a yerleştirir; HF layer-wise KV nesnesini doğrudan taşımaz. İki BF16 8B kopyası tek 32 GB kart için riskli. HF'ye bağlı Diagnostics adaptörü yeniden yazılmalı; prefix-cache politikası açıkça kaydedilmeli. Prefix caching'i kapatmak tüm vLLM optimizasyonlarını kapatmak değildir.

**Quantization:** daha küçük ağırlık belleği sağlayabilir, hız artışı garanti değil. Alignment ve sayısal davranışı değiştirebilir. Yalnızca bir yöntemi quantize edip diğer BF16 koşullarla aynı kontrol gibi karşılaştırma. Yeni koşulda bütün yöntemler aynı model/precision politikasını paylaşsın.

**Kabul testi:** 5–10 ortak soruda bellek/hız/doğruluk ve final conditioning yolu doğrulanmadan full800 başlatılmaz. Resmî HF referansı korunur; sonuçlar tek koşu gibi birleştirilmez.

## 9. Rapor çıktıları ve uygulama sırası

Önce P0 prompt sözleşmesi/testleri + KV referansı + ölçüm; sonra P1 kısa performans pilotu; en son gerekiyorsa P2 backend/precision deneyi. Uzun full koşu ancak pilot bellek bütçesine uyup dosya/ölçüm kontrollerinden geçerse başlar. Mevcut uzun koşuyu durdurma/yeniden başlatma kullanıcı kararıdır.

Üretilecek raporlar:

- `session_manifest.json`: environment, donanım, sürümler, değişmez deney ayarları.
- `question_metrics.csv`: zaman, gerçek tokenlar, final/ara limit durumu, hata ve tamamlanma.
- `agent_metrics.csv`: ajan bazında giriş/çıkış, TTFT, süre, allocated/reserved bellek.
- `gpu_sessions/*.csv`: UTC session telemetrisi; mümkünse shared/RAM verisi.
- `prompt_audit.jsonl`: dört koşulun modelin gerçekten gördüğü prompt ve template ayarları; gold olmadan.
- Ayrı aktivasyon artefactları ve dağılım/norm istatistikleri; hız pilotunda ölçüm açık/kapalı ek yükü.
- Kısa analiz: aynı soru çiftlerinde süre/token, bellek-zaman ilişkisi, sıra etkisi, OOM/limit ve tamamlanamama. Başarısız örnekler sessizce elenmez.

Aktivasyon dağılımlarının yaklaşması semantik doğruluk kanıtı değildir. Bellek taşması bitmiş cevapları otomatik yanlış yapmaz; özellikle performans ölçümlerini etkiler. Eski ve yeni prompt sonuçları farklı deney sürümleri olarak raporlanır.

## Kaynaklar

- [Sabit resmî kaynak](https://github.com/Gen-Verse/LatentMAS/tree/9a9e4d331eb11430bd9e64754c6b252b06d73031): HF/vLLM yolları ve tekrar üretim uyarıları.
- [Makale](https://arxiv.org/html/2511.20639v3): deney ortamı, yöntem ve değerlendirme protokolü.
- [PyTorch CUDA bellek yönetimi](https://docs.pytorch.org/docs/main/notes/cuda.html): allocated/reserved ayrımı.
- [PyTorch empty_cache](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.empty_cache.html).
- [PyTorch allocator limiti](https://docs.pytorch.org/docs/main/generated/torch.cuda.memory.set_per_process_memory_fraction.html).
- [NVIDIA sistem belleği fallback açıklaması](https://nvidia.custhelp.com/app/answers/detail/a_id/5490/~/system-memory-fallback-for-stable-diffusion).
- [vLLM platform desteği](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/index.html).
