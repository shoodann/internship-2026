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

HF/KV, HF/replay ve vLLM/replay yolları sırayla test edilir. Token/TTFT, aktivasyonlar, ortak latent hazırlık ve GPU telemetrisi doğrulanır. Başarısızlıkta log yolu ve düzeltme açıklaması yazılır. İlerlemeyi izleme komutu terminalde gösterilir.

## 4. Yalnız READY aldıktan sonra full

```bash
bash scripts/mixed_wsl.sh full
```

Full, başarılı güncel GPU kontrol belgesi olmadan başlamaz. Kod/ortam veya doğrulanmış kayıtlar değişirse yeniden `ready` gerekir. Kesintide aynı full komutunu kullan; tamamlanan sonuçlar korunur. Altyapı PASS'i cevap doğruluğu garantisi değildir.

## Ayrıntılar

- [WSL kurulum, FAIL çözümleri ve test kapsamı](WSL_MIXED_README.md)
- [Performans incelemesi ve plan](PERFORMANCE_REVIEW_README.md)
- [Arşiv: eski Windows/8B talimatları](LEGACY_WINDOWS_8B.md) — yeni deneyde kullanma.

CPU regresyon testleri geçmiştir. Hedef RTX5090/WSL üzerinde gerçek GPU kontrollerini kullanıcı çalıştırmalıdır; bu makine için henüz READY iddiası yoktur.
