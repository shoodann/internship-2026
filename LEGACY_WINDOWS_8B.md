# Arşiv: eski Windows / 8B deneyi

Bu belge güncel talimat değildir. Yeni akış için ana README'yi izle. Bu PowerShell runner artık yalnız açık -LegacyWindows onayıyla çalışır.

## Yeni ana akış: WSL + 4B + karma600

**Yeni deney için [WSL_MIXED_README.md](WSL_MIXED_README.md) rehberini izle.** CRUXEval-O, ZebraLogicBench ve GT Bench; ortak latent hazırlıktan iki solver; HF/vLLM smoke karşılaştırması. Kurulum `requirements-wsl.txt` ile ayrı Linux ortamındadır. GPU smoke henüz hedef makinede doğrulanmadı. Aşağıdaki Windows/8B talimatları önceki koşuyu belgelemek için korunuyor.

Mevcut WSL'de repo klasöründe: `bash scripts/mixed_wsl.sh check` → FAIL'lerde gösterilen FIX adımları → `bash scripts/mixed_wsl.sh ready` → yalnız READY sonrası `bash scripts/mixed_wsl.sh full`. Full, güncel ortamın üç gerçek GPU smoke kontrolü geçmeden başlamaz.

Performans sorunları, kod konumları, kanıtlar ve uygulanacak çözüm/test listesi: [PERFORMANCE_REVIEW_README.md](PERFORMANCE_REVIEW_README.md). Bu belge bir plandır; optimizasyonlar henüz uygulanmadı.

Qwen3-8B ile CRUXEval-O'nun **800 sorusunu dört koşulda** çalıştırıyoruz: tek ajan, TextMAS, final reasoning açık LatentMAS ve final reasoning kapalı LatentMAS. Toplam **3.200 cevap**; 20 latent adım ve metin üretimi başına 4096 token. Sonuçlar ayrı klasörlere kaydedilir.

## 1. Repo klasöründe PowerShell aç

Masaüstündeki **LatCom** klasörünü, ardından içindeki **internship-2026** repo klasörünü aç. Dosya Gezgini'nin adres çubuğuna `powershell` yazıp Enter'a bas. Bu klasörde `README.md` ve `scripts` görünmeli.

## 2. Güncel kodu çek (pull)

Komutları sırayla çalıştır:

```powershell
git status --short
git lfs install --local
git fetch origin
git switch cuda-rtx5090
git pull --ff-only origin cuda-rtx5090
Set-ExecutionPolicy -Scope Process Bypass
```

`git lfs` bulunamazsa Git LFS kurulumu gerekir; kurulduktan sonra aynı komutları tekrar çalıştır.

`git status` yerel değişiklik gösterirse veya bir Git komutu hata verirse çıktıyı bana gönder; dosyaları silme/reset yapma. GitHub giriş isterse kendi Git giriş penceresinden giriş yap.

Mevcut sanal ortamı aktifleştir:

```powershell
.\.venv-cuda\Scripts\Activate.ps1
```

Terminalde `(.venv-cuda)` görünür. Ortam henüz yoksa aşağıdaki Setup adımından sonra aktifleştir. Scriptler Python yolunu doğrudan kullandığından aktivasyon unutulsa da doğru ortamı kullanır.

## 3. Hızlı kontrolü çalıştır (smoke)

```powershell
.\scripts\run_experiment.ps1 -Stage Smoke
```

Bu kontrol paketleri, CUDA/BF16 ve GPU'yu kontrol eder; **aynı tek soruyu dört koşulda** çalıştırır. Model yükleme, generation, KV/latent yolu, soru eşleşmeleri, final ayarları, ölçümler ve sonuç/aktivasyon dosyaları denetlenir. İlk çalıştırmada indirme/model yükleme nedeniyle birkaç dakika veya daha uzun sürebilir.

Sonunda **`SMOKE PASSED`** ve full komutu görünürse sonraki adıma geç. `FAIL`/hata varsa dur ve çıktıyı bana gönder. `WARN`, cevapların sonradan incelenmesi gerektiğini belirtir; smoke cevap doğruluğunu puanlamaz.

**Yalnızca ortam/model eksikse**, bir kez aşağıdakini çalıştırıp smoke'u tekrar dene. Çalışan kurulumu yeniden kurmana gerek yok.

```powershell
.\scripts\run_experiment.ps1 -Stage Setup
.\scripts\run_experiment.ps1 -Stage Smoke
```

## 4. Tam deneyi başlat

Smoke başarılı olduktan sonra:

```powershell
.\scripts\run_experiment.ps1 -Stage Full
```

Terminali açık bırak; bilgisayarın uykuya geçmesini engelle. Uzun sürecek; kesin bitiş süresi yok. **`FULL COMPLETED AND CHECKED`** yazdığında tamamlanmıştır. Sonuç klasörünün yolu terminalde gösterilir.

**Kesilirse aynı Full komutunu tekrar çalıştır.** Bitmiş sorular atlanır; yarım kalan soru yeniden çalışır. Sonuç klasörünü silme veya ayarları değiştirme. Smoke ve Full kayıtları ayrıdır.

## 5. Sonuçları GitHub'a gönder (push)

Deney tamamlandıktan sonra aynı repo klasöründe:

```powershell
git status --short
git add -- "experiments/cruxeval-o-qwen3-8b-mentor-*"
git lfs status
git diff --cached --stat
git commit -m "Add Qwen3-8B full CRUXEval four-condition results"
git push origin cuda-rtx5090
```

`git add` varsayılan yeni deney klasörlerini ekler; model ve sanal ortam eklenmez. Özel `-OutputRoot` kullandıysan komutta onun yolunu ver. `.npz`, `.npy`, `.jsonl` ve `.pt` dosyaları Git LFS üzerinden gönderilir; `git lfs status` listesinde yeni büyük dosyaları görebilirsin. CSV ve grafikler normal Git ile izlenir. LFS yüklemesi bitene kadar push komutunu açık bırak. GitHub LFS depolama/aktarım kotası dolarsa push hata verebilir; o durumda çıktıyı bana gönder. Listeyi kontrol et; alakasız dosyalar veya hata varsa çıktıyı bana gönder. `nothing to commit` çıkarsa yeni dosya yoktur. Push reddedilirse **force push yapma**; hata çıktısını gönder. Başarılı push'tan sonra bana haber vermen yeterli.

## İsteğe bağlı flag'ler

Normal kullanımda yukarıdaki komutlar yeterli; varsayılanları değiştirmek gerekmez.

| Flag | Varsayılan | Açıklama |
|---|---|---|
| `-Stage` | `Smoke` | `Setup`: kurulum; `Smoke`: 1 soru/koşul; `Full`: tüm seçilen sorular. |
| `-Model` | `Qwen/Qwen3-8B` | Model; Setup ve deneyde aynı değeri kullan. |
| `-Samples` | `800` | Full'da koşul başına soru sayısı. |
| `-LatentSteps` | `20` | Ara ajan başına latent adım sayısı. |
| `-MaxNewTokens` | `4096` | Her metin üretiminin token tavanı. |
| `-Seed` | `67` | Sabit soru sırası ve sampling seed'i. |
| `-Methods` | Dört koşul | `baseline`, `text_mas`, `latent_mas`, `latent_mas_direct`. Sonuncuda final reasoning kapalıdır. |
| `-OutputRoot` | Otomatik | Ayrı bir tekrar için yeni sonuç klasörü; smoke'a `-check-v2` eklenir. |
| `-Python` | `.\.venv-cuda\Scripts\python.exe` | Kullanılacak Python executable'ı. |

Örneğin yalnızca kısa bir pilot istenirse:

```powershell
.\scripts\run_experiment.ps1 -Stage Full -Samples 25
```

Ham cevaplar `results.jsonl`, ayarlar `manifest.json`, özetler `summary.csv` dosyalarında; GPU kayıtları ve latent aktivasyon grafikleri de deney klasöründe bulunur. `correct=null` normaldir: cevapları daha sonra elle puanlayacağız.
