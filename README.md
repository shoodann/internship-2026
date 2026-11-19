# RTX 5090: WSL / vLLM karma benchmark

Güncel deney **main** dalında: Qwen3-4B; CRUXEval-O, ZebraLogicBench ve GT Bench'ten 200'er soru. WSL zaten mevcut; yeniden kurulum gerekmiyor. Windows `.venv-cuda` bu akışta kullanılmaz.

## 1. WSL terminalinde repo klasörünü aç ve güncelle

```bash
git status --short
git switch main
git pull --ff-only origin main
```

Yerel değişiklik/hata varsa reset veya force kullanma; çıktıyı paylaş.

## 2. Mevcut ortamı kontrol et

```bash
bash scripts/mixed_wsl.sh check
```

`.venv-wsl` varsa otomatik seçilir. Kontrol her adım için **PASS/FAIL, hata ve FIX önerisi** yazar. Eksik paket/model/kurulum adımını gösterilen FIX ile düzelt; sonra aynı komutu tekrar çalıştır. Otomatik sudo, sürücü kurulumu veya ortam silme yok.

## 3. Gerçek GPU kontrolleri

Ön kontroller geçtikten sonra:

```bash
bash scripts/mixed_wsl.sh ready
```

Bu tek komut ortamı, HF/KV, HF/replay ve vLLM/replay yollarını test eder; ardından CUDA Graph açık/kapalı × prefill2048/4096 performans taramasını yapar. Aynı üç smoke sorusunda iki tekrar sonrası en hızlı geçerli ayar dokuz smoke sorusunda yeniden doğrulanır. Token/TTFT, aktivasyonlar, ortak hazırlık ve GPU telemetrisi kontrol edilir. Sonunda seçilen flag'ler ve full komutu yazdırılır. Ayrı test komutları çalıştırman gerekmez. Log/takip yolları terminalde gösterilir; zaman alabilir.

### Önceki üç smoke bittiyse: yalnız kalan performans testi

19 Kasım oturumundaki tamamlanmış sonuçları koruyarak devam etmek için:

```bash
bash scripts/mixed_wsl.sh performance experiments/readiness/20261119T100100Z-8040
```

Serialization hatası için daha önce `VLLM_ALLOW_INSECURE_SERIALIZATION=1` eklediysen önce `unset VLLM_ALLOW_INSECURE_SERIALIZATION` çalıştır. Kapanış temizliği artık fonksiyon yerine isimli worker RPC kullanıyor. Ayrıntılar: [WSL hata ve darboğaz incelemesi](WSL_DIAGNOSTICS_20261119.md).

Bu yol önce ucuz ortam kontrollerini, eski kayıtların bütünlüğünü, aynı model/soru/bütçeleri ve güncel prompt'larla eşleşmesini denetler. Eski üç uzun GPU smoke'u tekrarlamaz; ardından **güncel kodla** performans pilotlarını ve kazananın dokuz soruluk doğrulamasını çalıştırır. Eksik/uyumsuz kayıt varsa FAIL verir. Eski koşular yeni HF kodunun GPU doğrulaması sayılmaz; bu devam yolu yalnız yeni vLLM full koşusuna izin verir. Yeni HF full karşılaştırması için `ready` kullan.

Önceki ölçümler ve sınırlamaları: [19 Kasım smoke raporu](READINESS_RESULTS_20261119.md). ZebraLogic'in eski donmuş `gold` alanı boş şablondur; doğru, yayımlanmış anahtar `data/mixed600-v1-answers.json` içinde ayrı tutulur. 609 sorunun tamamı için ID/soru eşleşmesi ve hash denetlenir; yeni kayıtların `verified_gold` alanı kullanılır. Eski sonuç dosyaları değiştirilmez.

Güncel üretim politikası: metin üreten her thinking ajanına **4096 düşünme + 1024 cevap tokenı**. Model `</think>` üretirse erken cevaba geçilir; düşünme bütçesi dolarsa Qwen'in resmî örneğindeki “I have to give the solution … now” yönlendirmesi ve `</think>` eklenip cevap aşaması başlatılır. Baseline, TextMAS'ın dört ajanı ve LatentMAS final solver'ı thinking açıktır. Dördüncü ablasyonun latent-direct solver'ı thinking kapalıdır ve yalnız 1024 cevap tokenı kullanır; latent hazırlık iki final arasında ortaktır. Latent ara ajanlar hâlâ 30'ar adımdır. Bu politika eski toplam-4096 koşusundan farklıdır; performans pilotu yeni politikayı baştan sınar.

## 4. Yalnız READY aldıktan sonra full

```bash
bash scripts/mixed_wsl.sh full
```

Full, güncel GPU kontrolü ve performans profili olmadan başlamaz; seçilmiş `--engine-mode` ve `--prefill-tokens` flag'lerini otomatik kullanır ve çıktı klasörüne profil adını ekler. Kod/ortam veya doğrulanmış kayıtlar değişirse yeniden `ready` gerekir. Kesintide aynı full komutunu kullan; tamamlanan sonuçlar korunur. Altyapı PASS'i cevap doğruluğu veya her soruda en yüksek hız garantisi değildir.

## Ayrıntılar

Güncel latent bütçesi **ajan başına 30**, planner/critic/refiner toplam **90 adım**. ON/OFF solver aynı hazırlığı paylaşır. Eski 20-adımlık sonuçlar korunur; yeni klasör adı `s30` içerir. Tarihsel smoke denetimindeki 20 değeri eski kayıtları doğrulamak içindir; güncel pilot/full 30 kullanır. Bu değişiklik eski READY'yi geçersiz kılar; full öncesi aynı `performance` komutunu çalıştırıp READY bekle. Adım artışının doğruluğu artırdığı henüz ölçülmedi.

19 Kasım tamamlanan taramada CUDA Graph + prefill2048 seçildi. [Performans ve cevap raporu](PERFORMANCE_RESULTS_20261119.md). Yeni baseline sistemi kısa bir planla→kontrol et→iyileştir→cevapla talimatı içerir (`roles-v2-structured-baseline`); thinking açık kalır. Eski sonuçlar eski prompt'a aittir. Bu prompt değişikliği eski READY'yi geçersiz kılar; yukarıdaki `performance` komutuyla güncel pilotu doğrulamadan yeni full başlamaz.

- [WSL kurulum, FAIL çözümleri ve test kapsamı](WSL_MIXED_README.md)
- [Performans incelemesi ve plan](PERFORMANCE_REVIEW_README.md)
- [Arşiv: eski Windows/8B talimatları](LEGACY_WINDOWS_8B.md) — yeni deneyde kullanma.

CPU regresyon testleri geçmiştir. Yeni runtime düzeltmeleri ve performans ayarları hedef RTX5090/WSL üzerinde yukarıdaki komutla doğrulanmalıdır; henüz performans READY iddiası yoktur.
