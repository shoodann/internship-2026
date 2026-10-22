# LatentMAS - Sunum Notları

Bu dosya, okuma ilerledikçe sunumda kullanılabilecek çekirdek fikirleri kısa maddeler hâlinde biriktirmek içindir.

## İlk çekirdek maddeler

- **Ana fikir:** LatentMAS, agent'ların hem kendi iç reasoning sürecini hem de agent'lar arası iletişimi metne decode etmeden latent uzayda yürütür. Çerçevenin iki temel parçası auto-regressive latent thought generation ve KV-cache tabanlı latent working memory transfer'dır.

- **Input-output alignment:** Son katman hidden state'leri doğrudan input embedding olarak geri beslenirse distribution mismatch ve representation drift oluşabilir. Bu nedenle $e = hW_a$ dönüşümü kullanılır. İdeal sezgi $W_a \approx W_{\text{out}}^\dagger W_{\text{in}}$ iken pratik çözüm ridge-regularized formdur. $W_a$, dağılımları birebir eşitlediğini garanti etmez; aradaki fark için bir üst sınırı küçültmeye çalışır.

- **Theorem 3.1 - expressiveness:** Linear Representation Hypothesis altında $m$ latent adımın lossless metinsel temsili en az

  $$
  \Omega\!\left(\frac{d_h m}{\log |V|}\right)
  $$

  token gerektirir. Kanıtın omurgası, $3^{d_hm}$ latent sequence ile $|V|^{m'}$ text sequence sayılarını karşılaştıran bir counting argument'tır. Bu sonuç temsil kapasitesi hakkındadır; tek başına gerçek reasoning kalitesinin daha yüksek olduğunu kanıtlamaz.

- **Latent working memory ve Theorem 3.3:** Önceki agent'ın tüm katmanlardaki KV cache'i, hem giriş bağlamını hem de üretilen latent düşünceleri taşıyan ortak çalışma belleği olarak sonraki agent'a aktarılır. Makale bu aktarımın, önceki agent çıktısını doğrudan input vermekle eşdeğer bilgi koruduğunu iddia eder. KV aktarımı ayrıca hidden state'leri yeniden hesaplama ihtiyacını azaltır.

- **KV-cache aktarımının biçimi:** Agent 1'in her $l$ katmanındaki $(K_{A_1}^{(l)}, V_{A_1}^{(l)})$ cache'i, Agent 2'nin aynı $l$ katmanındaki mevcut cache'in önüne sequence ekseninde eklenir; Agent 2'nin kendi cache'i replace edilmez. Agent 2'nin yeni query'leri birleşik key kümesiyle eşleşir ve attention ağırlıkları üzerinden ilgili value'ları okur.

- **Theorem 3.3'ün önemli sınırı:** Kanıt, cache'teki key/value tensörlerinin aynı modelin aynı geçmiş girdilerden yeniden hesaplayacağı tensörlerle özdeş olduğunu kullanır. Bu nedenle theorem, farklı ağırlıklara veya uyumsuz katman/KV geometrilerine sahip keyfî iki model arasında doğrudan KV aktarımının çalışacağını tek başına kanıtlamaz.

- **Deneysel bulgu - tied embedding alignment:** Qwen3-0.6B `tie_word_embeddings=true` kullandığı için $W_{out}=W_{in}$ ve alignment matrisi yaklaşık $W_a=I/\beta$ biçimine indirgenmektedir. Paper-style tek-state $\beta$ tahmini aktivasyonları fazla küçültürken, ayrı calibration ve validation prompt'larıyla yapılan robust scale calibration merkezî aktivasyon genişliğini input embedding dağılımına daha iyi yaklaştırdı. Bu durum, full-matrix alignment kazanımının scalar-scale baseline'a karşı ayrıca raporlanması gerektiğini gösterir.

- **Paper ile resmî implementasyon arasındaki fark:** Makaledeki kapalı formda global $1/\beta$ çarpanı bulunmasına rağmen resmî kod explicit $\beta$ kullanmaz. Bunun yerine her $hW_a$ vektörünü çalışma anında input embedding satırlarının ortalama L2 normuna getirir. Dolayısıyla pratik mekanizma yalnızca lineer alignment değil, `alignment + adım-başına dinamik norm eşleme` bileşimidir.

- **Repo tarzı latent rollout:** Prompt bir kez KV-cache'e çevrilir; sonraki her latent adımda yalnızca aligned latent embedding işlenerek tüm katmanlardaki cache'e bir pozisyon eklenir. Uzman agent'ın biriktirdiği cache daha sonra ayrı bir judger agent'a aktarılır. Bu ayrım, latent thought generation ile görünür answer decoding'in farklı roller olduğunu gösterir.

- **Deneysel bulgu - sayısal uyum semantik uyum değildir:** Qwen3-0.6B repo tarzı deneyinde her aligned latent vektörün L2 normu hedef `0.925069` değerine oturdu ve standard deviation yaklaşık `0.02890` kaldı. Buna rağmen direct ve latent+judger koşulları aynı yanlış `FINAL: 1` cevabını verdi. Alignment'ın aktivasyon ölçeğini düzeltmesi, reasoning bilgisinin korunduğunu veya kullanıldığını tek başına garanti etmez.

- **Deneysel bulgu - çöküş biçimi değişti:** Eski sabit-beta deneyindeki `:` tokenına `%99,73` olasılıklı çöküş, repo tarzı norm eşleme ve incremental KV-cache ile tekrarlanmadı. Yeni top-token izi `We → ’s → 工作 → completed → 完成了 → 了 → 3 → 3 → 3 → 3` oldu; yani mekanik kararlılık iyileşirken trajectory çözüm üretmek yerine prompt'un çok dilli bir gölgesine dönüştü.

- **Deneysel bulgu - latent attractor:** Son latent adımlarda ardışık hidden cosine değerleri yaklaşık `0.96-0.98` seviyesine çıktı. Bu, trajectory'nin sayısal olarak kararlı fakat semantik açıdan verimsiz bir attractor'a yakınsadığını düşündürür. Küçük model kapasitesi, doğru çalışan alignment ve cache aktarımından sonra kalan temel darboğazdır.

- **Kurtarma deneyi - olumsuz fakat açıklayıcı sonuç:** Qwen3-0.6B üzerinde `<think>`, official $W_a$, adım-başına norm, üç expert, incremental KV-cache ve repo sampling ayarları birlikte denendi. Direct kontrol üç seed'de `2/3` doğruyken tamamlanan latent seed `11` koşullarında 1-step cevap doğru sayıya tutarsız reasoning ile tesadüfen ulaştı, 5-step boş/EOS verdi, 10-step soruyu tekrarladı. Bu sınırlı sonuç latent avantaj göstermedi.

- **Evaluator dersi:** “Beklenen sayı metinde geçti” metriği doğruluk değildir. Latent 1-step çıktısında `20` bulunmasına rağmen önerilen yaşlar problem koşullarını sağlamıyordu; manuel çözüm denetimi cevabı yanlış sınıflandırdı. Özellikle küçük modellerde final-answer matching, reasoning kalitesini ciddi biçimde abartabilir.

- **Repo uyarlamasını doğru adlandırmak:** Deneyimiz resmî mekanizmanın alignment, adım-başına norm eşleme, incremental latent rollout, katman bazlı KV-cache aktarımı ve ayrı Judger parçalarını benimser. Ancak resmî `Planner → Critic → Refiner` yerine `Analyst → Verifier → Critic`, benchmark verileri yerine altı yerel matematik görevi ve 4B–14B yerine 0.6B model kullanır. Bu nedenle çalışma tam replikasyon değil, kaynak kısıtlı mekanizma sınamasıdır.

- **`<think>` kontrollü bir hiperparametredir:** Resmî repo suffix'i yalnızca `--think` açıldığında bütün agentlara ekler; latent yöntemin zorunlu parçası değildir. Tam karşılaştırmada suffix kapalı tutularak latent KV-cache etkisi reasoning-mode tetikleyicisinden ayrılır. `think on/off` ancak ayrı bir bileşen ablasyonu olarak yorumlanmalıdır.

- **Tam karşılaştırma sonucu:** Qwen3-0.6B, altı görev ve üç seed üzerinde direct `14/18`, text reasoning `15/18`, latent-1 `11/18`, latent-5 `13/18`, latent-10 `13/18` doğru üretti. Bu deneyde latent yöntem accuracy üstünlüğü göstermedi.

- **Hız–doğruluk takası:** Latent-5 ortalama `218` görünür token ve `121,1 sn`; text reasoning `322` token ve `160,7 sn` kullandı. Latent-5 yaklaşık %32 daha kısa ve %25 daha hızlıydı, fakat accuracy `11,1` yüzde puan daha düşüktü. Verimlilik iddiası kalite ölçümünden ayrı raporlanmalıdır.

- **Daha fazla latent adım her zaman daha iyi değildir:** `1 → 5` adım doğruluğu `%61,1 → %72,2` artırdı; `5 → 10` hiçbir toplam kazanım sağlamadı. Latent step sayısı teorik kapasite göstergesi değil, doğrulanması gereken görev/model hiperparametresidir.

- **Norm stabilitesi ve semantik başarısızlık birlikte görülebilir:** Alignment bütün latent embedding'leri yaklaşık `0.925069` L2 normunda tuttu. Critic hidden cosine step 9–10'da yaklaşık `0.96` değerine ulaştı; buna rağmen 10-step accuracy 5-step'i geçmedi. Sayısal kararlılık ve trajectory yakınsaması doğru reasoning kanıtı değildir.

- **Görev bağımlılığı:** Latent koşullar discount, rate ve probability görevlerinde güçlü; production ve algebra görevlerinde zayıftı. Özellikle zaman ifadelerini ve oranları doğru yorumlama hataları cache zinciri boyunca düzeltilemedi. Tek toplam accuracy, yöntemin hangi reasoning türünde bozulduğunu gizleyebilir.

## Teorem ve remark kontrol listesi

Sunum hazırlanırken makaledeki her theorem ve remark ayrı ayrı ele alınacak; iddia, varsayım, kanıt fikri ve sınırlama belirtilmeden tamamlandı sayılmayacak.

- [x] **Theorem 3.1:** Latent thought expressiveness ve counting argument.
- [x] **Remark 3.2:** Teorik verimlilik oranı ve hidden dimension ile ölçeklenme.
- [x] **Theorem 3.3:** KV-cache tabanlı information preservation; aynı K/V üzerinden induction kanıtı.
- [ ] **Theorem 3.4:** LatentMAS ve text-based MAS karmaşıklık karşılaştırması.
- [ ] **Theorem A.1:** Alignment objective'inin Wasserstein distance için upper bound oluşturması.
- [ ] **Appendix'teki diğer theorem/remark ifadeleri:** Sunum öncesi tam liste PDF üzerinden son kez doğrulanacak.

## Aday modeller

- **Qwen3-1.7B - ara ölçek doğrulaması:** Qwen3-0.6B ile aynı aile ve tokenizer yapısını korurken daha yüksek temsil kapasitesi sunar. Aynı latent protokolü değiştirmeden model ölçeğinin semantik trajectory ve judger başarısına etkisini sınamak için kullanılacaktır.

- **Qwen3-8B:** Makalede kullanılan model ailesiyle doğrudan uyumlu, yeterince yetenekli ve hidden state ile KV-cache erişimi açısından ana deney modeli olmaya en uygun adaydır.
- **Qwen3-4B:** Qwen3-8B ile aynı ailede olup daha az kaynak tükettiği için implementasyon, hata ayıklama ve hızlı ablation deneylerinde kullanılacaktır.
- **Granite 3.3-8B-Instruct:** Güçlü reasoning ve function-calling yetenekleriyle, yöntemin Qwen dışındaki bir model ailesine genellenebilirliğini sınamak için kullanılacaktır.
- **Phi-4 Mini Instruct:** Küçük boyutuna rağmen güçlü reasoning ve tool-calling yetenekleri sunduğu için düşük maliyetli deneyler ve parameter sweep çalışmaları için kullanılacaktır.
- **Mistral 7B Instruct v0.3:** Sade, olgun ve yaygın desteklenen decoder-only mimarisi sayesinde güvenilir bir karşılaştırma ve kontrol modeli olarak kullanılacaktır.
- **Llama 3.1-8B Instruct:** Makalenin deneylerinde Llama ailesinin de kullanılması nedeniyle paper replication ve model aileleri arası karşılaştırma için kullanılacaktır.

# Qwen3-8B ara bulgusu

- Basit sekiz görevde model direct ve visible-text koşullarını neredeyse tavana taşıdığı için bu veri seti latent reasoning farkını ölçmekte yetersiz kaldı; daha zor, 10 görevlik benchmark-inspired suite'e geçildi.
- Yarım kalan `full-tasks-001` koşusu yöntem üstünlüğü kanıtlamaz: direct ve text tamamlandı, latent hücrelerin yalnızca 46/72'si üretildi.
- LaTeX biçimindeki doğru kesirler düz metin `answer_mentioned` kontrolünde yanlış negatif üretti. Slaytta otomatik string eşlemenin değil, normalize edilmiş veya manuel değerlendirmenin esas alınması gerektiği belirtilmeli.
- Yeni protokol accuracy yanında model/alignment yükleme süresi, koşul süresi, prompt/latent/output token bütçesi ve throughput raporlayacak. Böylece latent yaklaşımın yalnızca doğruluğu değil hesaplama maliyeti de karşılaştırılacak.
- Yeni `latent-0` kontrolü expert prompt'ları ile KV aktarımını koruyup aligned latent vektör eklemiyor. Böylece latent-1 ile arasındaki fark, latent adımın prompt/cache etkisinden ayrılmış marjinal katkısı olarak yorumlanabilir.

