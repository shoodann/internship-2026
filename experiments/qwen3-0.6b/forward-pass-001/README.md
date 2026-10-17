# Qwen3-0.6B Forward Pass 001

Bu deney, DirectML üzerinde tek bir forward pass ile Qwen3-0.6B'nin white-box çıktılarını inceler.

## Görseller

- [`architecture.html`](architecture.html): 28 decoder katmanlı mimariyi, tek decoder bloğunun içini ve katman başına KV-cache akışını gösteren ayrıntılı diyagram.
- [`distributions.html`](distributions.html): Input embedding ve son hidden-state dağılımlarını kendi ölçeklerinde gösteren yoğunluk grafikleri; ayrıca standart sapmayı logaritmik eksende doğrudan karşılaştırır.
- `architecture.svg` ve `distribution.svg`: İlk hızlı taslaklar; yeni değerlendirmede HTML görselleri kullanılmalı.

## Veri dosyaları

- `metadata.csv`: Model, backend, dtype, prompt ve temel boyutlar.
- `architecture.csv`: Mimari bileşenlerin sayısal özeti.
- `input_embeddings.csv`: Her input tokenının 1024 boyutlu embedding vektörü.
- `last_hidden_states.csv`: Her tokenın son katmandaki 1024 boyutlu hidden-state vektörü.
- `hidden_state_statistics.csv`: Embedding ve her decoder katmanı için dağılım istatistikleri.
- `token_statistics.csv`: Token bazında input/output istatistikleri.
- `distribution_summary.csv`: Input embedding ve son hidden state genel karşılaştırması.
- `distribution_histogram.csv`: Ortak bin sınırlarıyla iki dağılımın histogram verisi.
- `kv_cache_statistics.csv`: Her katmanın key ve value cache şekilleri ve istatistikleri.
- `kv_cache_sample.csv`: Her katmanın son token, ilk KV head ve ilk 16 boyutundan örnek değerler.
- `next_token_top20.csv`: Son konumdaki en yüksek 20 logit.

## Okuma notu

Dağılım panellerinin yatay eksenleri bağımsızdır. Bu seçim her iki dağılımın şeklini görünür kılar; mutlak ölçek farkı ise alttaki logaritmik standart sapma karşılaştırmasında gösterilir. Bu örnekte output standart sapması input standart sapmasının yaklaşık **138,3 katı**, varyansı ise yaklaşık **19.133 katıdır**.

Bu tek promptluk inceleme, mekanizmayı görünür kılmak içindir; model davranışı hakkında genellenebilir istatistiksel sonuç sayılmaz.
