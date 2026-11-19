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

## 4. Yalnız READY aldıktan sonra full

```bash
bash scripts/mixed_wsl.sh full
```

Full, güncel GPU kontrolü ve performans profili olmadan başlamaz; seçilmiş `--engine-mode` ve `--prefill-tokens` flag'lerini otomatik kullanır ve çıktı klasörüne profil adını ekler. Kod/ortam veya doğrulanmış kayıtlar değişirse yeniden `ready` gerekir. Kesintide aynı full komutunu kullan; tamamlanan sonuçlar korunur. Altyapı PASS'i cevap doğruluğu veya her soruda en yüksek hız garantisi değildir.

## Ayrıntılar

- [WSL kurulum, FAIL çözümleri ve test kapsamı](WSL_MIXED_README.md)
- [Performans incelemesi ve plan](PERFORMANCE_REVIEW_README.md)
- [Arşiv: eski Windows/8B talimatları](LEGACY_WINDOWS_8B.md) — yeni deneyde kullanma.

CPU regresyon testleri geçmiştir. Hedef RTX5090/WSL üzerinde gerçek GPU kontrollerini kullanıcı çalıştırmalıdır; bu makine için henüz READY iddiası yoktur.
