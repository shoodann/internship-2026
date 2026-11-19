# CRUXEval-O — Qwen3-4B

Kurulum, smoke, hafif/tam koşu, kesintiden devam ve mentör için teslim adımları **[README.md](README.md)** içindedir. Bu sayfa kayıtlı protokollerin kısa eşlemesidir.

## Güncel protokol

Kısa Python fonksiyonlarının dönüş değeri tahmin edilir; kod çalıştırılmaz. Model `Qwen/Qwen3-4B`, batch 1, seed 67, temperature 0.6, top-p 0.95 ve metin üretim tavanı çağrı başına 4096 tokendır. Üç yöntem aynı soru listesini kullanır. Puanlama manueldir: `correct=null`, `evaluation_status=pending_manual` beklenir.

| Akış | Soru | Seçim boyutu | Latent adım / ajan | `direct_latent_final` |
|---|---:|---:|---:|---|
| Kayıtlı `smoke-002` | 3 / yöntem | 25 | 10 | true (latent) |
| Güncel script `-Stage Smoke` | 3 / yöntem | 200 | 20 | true (latent) |
| Kayıtlı `full-002` ve script `-Stage Full` | 200 / yöntem | 200 | 20 | true (latent) |
| En son eklenen `thinking-on-100` | 100, yalnızca latent | 200 | 20 | false |

`scripts/run_cruxeval_4b.ps1` eski smoke ile aynı `smoke-002` yolunu kullanır ama ayarları değişmiştir. Eski manifest bulunan makinede güncel `-Stage Smoke` ayar uyuşmazlığıyla durur. Yeni smoke için README'deki ayrı klasöre yazan bloğu kullanın; eski sonuçları silmeyin. Full ayarları kayıtlı `full-002` ile eşleşir ve bitmiş soruları atlar.

## Full wrapper

```powershell
.\scripts\run_cruxeval_4b.ps1 -Stage Full
```

Hedef `experiments/cruxeval-o-qwen3-4b-full-002/` altında `baseline`, `text_mas`, `latent_mas` için 200'er kayıttır. JSONL soru sonunda yazılır; manifest ve summary her yöntem klasöründedir. Wrapper GPU telemetrisi toplar; tekrar başlatıldığında telemetri dosyası yenilenir. Sampling RNG durumu kesintiden devamda geri yüklenmez.

## Son çözücü farkı

`full-002` latent yöntemde `--direct-latent-final` kullanır: final prompt doğrudan cevap ister ve Qwen chat template'inde `enable_thinking=False` uygulanır. Ara latent promptlar değişmez. Baseline/TextMAS metinsel reasoning kullanabilir; bu final ayarı hız/token karşılaştırmasında ayrıca belirtilmelidir.

`thinking-on-100` kontrolü bu flag olmadan, ilk 100 soruda tamamlanmıştır. Manifestte `think=false` bulunur; klasör adı `--think` flag'inin kullanıldığı anlamına gelmez. Bu iki ayarı aynı deney klasöründe karıştırmayın. Her iki koşu da henüz manuel puanlama beklemektedir.

## Tanılar

`latent_mas/activations/` altında soru bazında NPZ vektörleri, `input_reference.npz`, `alignment_distributions.png` ve `alignment_statistics.csv` bulunur. Grafik vocabulary olasılıklarını değil aktivasyon koordinatlarının ampirik dağılımını gösterir. Norm eşlemesi semantik başarı veya dağılımların örtüşmesi garantisi değildir. Aktivasyon kaydı süreye ek yük getirir; TTFT final cevabın tamamlandığı an değildir.

```powershell
.\.venv-cuda\Scripts\python.exe -m latentmas_official.plot_alignment --input experiments/cruxeval-o-qwen3-4b-full-002/latent_mas/activations
```
