# CRUXEval-O: ilk sonuç incelemesi

Kaynak: `cuda-rtx5090` dalının `c96880c` commit'indeki `full-002` ve `thinking-on-100` manifest/JSONL dosyaları. Ham kayıtlar değiştirilmedi. Son eklenen koşu, 100 soruluk latent son-çözücü kontrolüdür; henüz manuel etiket yoktur.

## Ortak 100 sorudaki gözlemler

Üç yöntemin 200 soruluk kayıtları, `thinking-on-100` manifestindeki ilk 100 soru kimliğine daraltıldı. Aşağıdaki token sayısı JSONL'deki `output_tokens` (ajan metinlerinin yeniden tokenize edilmiş toplamı); süre `elapsed_sec` ortalamasıdır.

| Koşul | Ortalama süre / soru | Ortalama çıktı tokenı | Otomatik literal eşleşmesi | Final üretimi token tavanında biten soru |
|---|---:|---:|---:|---:|
| Baseline | 33,63 sn | 1422,8 | 48 / 100 | 8 |
| TextMAS | 65,72 sn | 2577,2 | 51 / 100 | 0 |
| Latent, doğrudan final (`full-002`) | 4,08 sn | 74,0 | 25 / 100 | 2 |
| Latent, reasoning final (`thinking-on-100`) | 48,59 sn | 1082,3 | 49 eşleşme; 50 eşleşmeme; 1 puanlama hatası | 6 |

**Eşleşmeler doğrulanmış accuracy değildir.** Bunlar mevcut `benchmarks.score_prediction` fonksiyonunun Python 3.12 üzerinde ham `raw_prediction` ve `gold` alanlarına uygulanmasıyla elde edilen ön taramadır. CRUXEval puanlayıcısı son boxed cevabı (yoksa son satırı) çıkarır, `ast.literal_eval` ile karşılaştırır; format hataları ve uzun/malformed çıktılar elle incelenmelidir. Reasoning koşusundaki `sample_607` için `MemoryError: Parser stack overflowed` oluştu; bu soru yanlış cevap olarak sayılmadı. Deneyler `--manual-scoring` ile üretildiğinden bu çevrimdışı puanlama hatası GPU koşusunu etkilememiştir.

Baseline'da 5, latent reasoning koşusunda 5 soruda kapanmamış `<think>` etiketi vardır. Bu ve token tavanında kesilme, nihai cevap bulunamamasını açıklayabilir; tek başına içeriğin yanlış olduğunu kanıtlamaz.

## Bu aşamada ne söyleyebiliriz?

Doğrudan-final latent koşu çok kısa cevaplar üretir ve hızlıdır; ilk taramada daha az gold eşleşmesi verir. Son çözücüde metinsel reasoning'e izin verilince süre ve eşleşme sayısı birlikte yükselir. Bu iki değişimi birlikte görmek gerekir: 4,08 saniyelik süreyi yalnızca latent iletişimin verimlilik kazancı diye sunamayız.

Reasoning'e izin verilen latent koşulun ilk taraması baseline ve TextMAS'a yakın görünür. Manuel değerlendirme yapılmadan üstünlük veya eşdeğerlik sonucuna varamayız. Ayrıca sampling ve geçmiş koşuların kesintiden devam durumu, final ayarının tek başına etkisini kesin olarak izole etmez.

## Mantıklı sonraki adım

1. Ortak 100 soruyu soru kimliğiyle eşleyip ayrı bir değerlendirme tablosunda dört koşulu puanlamak; özellikle son cevabı olmayan, token tavanında kesilen ve formatı eşleyiciye uymayan cevapları incelemek. Ham JSONL'leri korumak.
2. Bu değerlendirme sonrası aynı final prompt/thinking ayarı ve token bütçesiyle baseline, TextMAS ve LatentMAS karşılaştırmasını sabitlemek. Doğrudan-final değişikliğini ayrı ablation olarak raporlamak.
3. Latent iletişimin gerçekten kullanıldığını sınamak için aynı ajan/prompt düzeninde latent-0, hizalama kapalı ve uygun ilgisiz/öz-üretilmiş mesaj kontrollerini planlamak. Mevcut üç yöntem karşılaştırması tek başına faydanın başka ajanın mesajından geldiğini göstermez.
4. Accuracy ile birlikte süre, gerçek generation tokenları, token-limit oranı ve aktivasyon/telemetri ek yükünü raporlamak. Doğrulama tamamlanmadan soru sayısını veya hiperparametre taramasını büyütmemek.

Bu adımlar öneridir; bu dokümantasyon düzenlemesinde model, prompt, puanlayıcı veya runner kodu değiştirilmedi ve yeni GPU deneyi başlatılmadı.
