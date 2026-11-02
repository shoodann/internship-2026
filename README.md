# LatentMAS — RTX 5090 üzerinde çalıştırma

**Qwen3-8B ile CRUXEval-O benchmarkının tamamını: 800 soru × 4 koşul = 3.200 cevap** karşılaştırıyoruz. Her koşul aynı soruları çözer; ajan başına **20 latent adım**, metin üretimi başına **4096 token** kullanılır.

| Koşul | Açıklama |
|---|---|
| `baseline` | Tek ajan. |
| `text_mas` | Metinle iletişim kuran ajanlar. |
| `latent_mas` | Latent/KV-cache iletişimi; son çözücüde metinsel reasoning'e izin verilir. |
| `latent_mas_direct` | Aynı latent düzenek; son çözücüde metinsel reasoning kapalıdır, yalnızca final cevap istenir. |

İki latent koşul ayrı sonuç klasörlerine yazılır. Doğrudan-cevap koşulu, final prompt ve Qwen thinking ayarını değiştirir; modelin açıklama yazmaması istenir.

## Çalıştırma

Windows PowerShell'de depo klasörünü açın. Mevcut kurulumu güncellemek için:

```powershell
git switch cuda-rtx5090
git pull --ff-only origin cuda-rtx5090
```

Tüm işlemler tek scriptte. **Yeni kurulumda** ilk komut ortamı kurar, modeli indirir ve GPU'da doğrular. Çalışan ortam/model zaten hazırsa Setup'ı atlayın.

```powershell
# Bir defalık kurulum (Python 3.12, Git ve NVIDIA surucusu gerekli)
.\scripts\run_experiment.ps1 -Stage Setup

# Once 3 soruyla kontrol: dort kosulu da calistirir
.\scripts\run_experiment.ps1 -Stage Smoke

# Kontrol tamamlaninca 800 sorunun tamamini dort kosulda calistir
.\scripts\run_experiment.ps1 -Stage Full
```

İlk indirme uzun sürebilir. Bir komut hata verirse sonraki adıma geçmeyin; hata çıktısını iletin. PowerShell scripti engellerse mevcut terminalde bir kez `Set-ExecutionPolicy -Scope Process Bypass` çalıştırın.

## Değiştirilebilen flag'ler

| Flag | Varsayılan | Açıklama |
|---|---|---|
| `-Stage` | `Smoke` | `Setup`: kurulum; `Smoke`: en fazla 3 soru; `Full`: seçilen soru sayısının tamamı. |
| `-Model` | `Qwen/Qwen3-8B` | Kullanılacak model. Setup'ta farklı model seçilirse deney komutlarında da aynı modeli verin. |
| `-Samples` | `800` | Koşul başına soru sayısı; varsayılan tüm benchmark. Smoke aynı listenin ilk 3 sorusunu kullanır. |
| `-LatentSteps` | `20` | Her ara ajanın latent adım sayısı. |
| `-MaxNewTokens` | `4096` | Her metin üretiminin token tavanı. |
| `-Seed` | `67` | Soru seçimi ve sampling seed'i. |
| `-Methods` | Dört koşul | Yukarıdaki koşul adlarından yalnızca seçilenleri çalıştırır. |
| `-OutputRoot` | Otomatik | Sonuç klasörü. Varsayılan isim model, aşama ve ayarları içerir. |
| `-Python` | `.\.venv-cuda\Scripts\python.exe` | Farklı sanal ortam kullanılıyorsa Python yolu. |

Örnekler:

```powershell
# Kisa pilot: 25 soru, dort kosul
.\scripts\run_experiment.ps1 -Stage Full -Samples 25

# Yalnizca reasoning kapali latent kosul, tum benchmark
.\scripts\run_experiment.ps1 -Stage Full -Methods latent_mas_direct

# Farkli latent butcesi
.\scripts\run_experiment.ps1 -Stage Full -Samples 25 -LatentSteps 10
```

## Kesilirse ve bitince

**Kesilirse aynı komutu tekrar çalıştırın.** Tamamlanan sorular atlanır; yarım kalan soru yeniden çalışır. Smoke toplam 12 cevap üretir; Full varsayılan olarak 3.200 cevap üretir. Smoke ve Full ayrı klasörlere yazılır. Aynı ayarla baştan bağımsız tekrar almak için yeni `-OutputRoot` verin. Mevcut sonuç klasöründe ayarları değiştirmeyin.

Script sonuç klasörünü terminale yazar. **Bu klasörün tamamını iletin:** ham cevaplar (`results.jsonl`), özet (`summary.csv`), ayarlar (`manifest.json`), aktivasyon grafikleri, ortam bilgisi ve GPU kayıtları içindedir. `correct=null` normaldir; cevaplar sonradan elle puanlanacaktır.
