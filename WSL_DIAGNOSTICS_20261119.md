# WSL performans pilotu — 19 Kasım 2026

Kaynak commit: `0d9276b`. Model `Qwen/Qwen3-4B`, BF16; vLLM 0.11.2.

## Serialization hatası

`experiments/performance/20261119T120725Z-13201/eager-p2048-r1.log`: 3 sorunun 12 koşul cevabı kaydedildikten sonra `close_engines()` içindeki `collective_rpc(cleanup_worker_distributed)` çöktü. Python fonksiyonu güvenli msgpack serializer tarafından reddedildi. Hesaplama değil kapanış hatası; subprocess başarısız çıkınca aday elendi. Bu düzeltme benim önceki kapanış kodumdaki eksikliği gideriyor.

Çözüm: `latentmas_hybrid.worker.CleanupExtension` vLLM'nin desteklediği `worker_extension_cls` ile yüklenir. RPC yalnız `latentmas_cleanup_distributed` metot adını gönderir; fonksiyon/pickle taşımaz. Worker kendi shutdown ve distributed temizliğini yapar; finally engine ve parent temizliği korunur. CPU regresyon testi RPC argümanının string olduğunu denetler. Hedef GPU'daki gerçek kapanış yeniden pilotta sınanmalı.

İkinci logda `VLLM_ALLOW_INSECURE_SERIALIZATION=1` görülüyor; bu workaround artık gerekli değil. Preflight unset yönlendirmesi verir. İkinci log yalnız 1/3 sorunun kayıtlarını içeriyor; paylaşılan logda son traceback yok, bu kesintinin nedeni kanıtlanmış değil.

```bash
git pull --ff-only origin main
unset VLLM_ALLOW_INSECURE_SERIALIZATION
bash scripts/mixed_wsl.sh performance experiments/readiness/20261119T100100Z-8040
```

Eski kayıtlar korunur. Yeni kod yeni performans oturumuna yazar; eski profil sonuçlarını yeni kod için onaylanmış saymaz.

## Neden üç soru?

Tarama her benchmark'ın smoke havuzundan en uzun bir soruyu seçer: toplam üç. Dört profil × iki tekrar × üç soru × dört koşul = 96 cevap; kazanan için dokuz soru × dört koşul = 36 ek cevap. Bu bir başarı benchmarkı değil, küçük profil seçme pilotudur. Kazanan doğrulaması başarısızsa diğer aday denenebilir.

## Pinned memory

vLLM 0.11.2 WSL algılanınca kapatıyor; bu sürümde `VLLM_WSL2_ENABLE_PIN_MEMORY` desteği yok. Yeni sürümlerin dokümanı bu flag'i sunuyor ama 0.11.2'ye aynı değişkeni vermek açmaz. Kullanıcının “sürüm destekliyorsa” şartına göre mevcut sürümde kapalı bırakıldı; sürüm yükseltmesi veya kütüphane override yapılmadı. Açık olmasının her iş yükünü hızlandıracağı da garanti değil: yeni doküman varsayılan kapalılık için küçük bir performans gerilemesini anıyor.

- [Sabit sürüm platform kontrolü](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/platforms/interface.py#L370-L381)
- [Yeni sürümlerin ortam değişkenleri](https://docs.vllm.ai/en/latest/configuration/env_vars/)

## Darboğazlar: gözlem ve olasılığı ayır

1. **Gözlendi: repo/venv/çıktı `/mnt/c/...` altında.** Microsoft Linux araçları için WSL'nin kendi dosya sistemini öneriyor. Import/JIT, çok sayıda küçük dosya ve artefact yazımı etkilenebilir. Repo ve Linux venv'i `~/projects/...` altında yeniden kurmak uygun sonraki adımdır; mevcut venv taşınmamalı. Model cache logda zaten `/home/.../hf-cache` altında, bu iyi. Bunun token üretimindeki yavaşlığın tamamını açıkladığı ölçülmedi. [Microsoft](https://learn.microsoft.com/en-us/windows/wsl/filesystems)
2. **Kontrol edilmeli: WSL RAM/CPU sınırı ve swap.** Model kopyaları, JIT/compile ve çıktı işleme host kaynaklarını tüketir. `free -h`, `vmstat 1`, `nproc` ile aktif swap/CPU baskısına bakılmalı; baskı görülmeden sistem ayarları değiştirilmedi.
3. **WSL sınırlaması: pinned/managed memory ve telemetri.** NVIDIA pinned RAM kapasitesinin sınırlı olduğunu, managed memory kullanımında performans kaybı olabileceğini belirtiyor. Bizde RAM'e spill olduğunu bu uyarılardan çıkaramayız. [NVIDIA](https://docs.nvidia.com/cuda/wsl-user-guide/)
4. **Uygulama kaynaklı, WSL'ye özgü değil:** batch1, HF+vLLM iki ağırlık kopyası, CPU'ya latent temsil kopyalama ve iki aşamalı cevapta yeniden prefill. Bunlar throughput ve gecikmeyi etkileyebilir; WSL ayarı değiştirmek bunları ortadan kaldırmaz.
5. **Gözlendi: opsiyonel DLPack extension JIT uyarısı.** Optimizasyon yolu kullanılamıyor; etkisi ayrıca ölçülmeli. Otomatik paket yükseltmesi yapılmadı.

## Eager ve CUDA Graph

Eager yürütmede GPU işlemleri normal akışta ayrı ayrı gönderilir. CUDA Graph, uygun tekrarlanan işlem dizisini kaydedip yeniden oynatarak CPU'nun GPU'ya iş gönderme maliyetini azaltır. Tek tek komut vermek ile hazır makroyu çalıştırmak gibi. Graph hazırlığı başlangıç süresi ve ek bellek getirebilir; değişken şekillerde her iş graph'a girmeyebilir. vLLM'de `enforce_eager=True` graph'ı kapatır; False kullanımına izin verir, her durumda daha hızlı olacağını garanti etmez. Bu yüzden ölçerek seçiyoruz. [NVIDIA açıklaması](https://developer.nvidia.com/blog/cuda-graphs/)
