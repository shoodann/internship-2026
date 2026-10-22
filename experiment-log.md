# LatentMAS Deney Günlüğü

Bu dosya kurulumları, testleri ve deney sonuçlarını kısa ve tekrarlanabilir biçimde kaydeder.

## Kayıt standardı

Her kayıt aşağıdaki alanları kullanır:

- **ID / Tarih / Durum:** Benzersiz kayıt, yerel tarih ve `PASS`, `FAIL`, `BLOCKED` veya `PLANNED`.
- **Amaç:** Test edilen tek ana soru.
- **Ortam:** Donanım, backend, model, dtype ve önemli paket sürümleri.
- **Adımlar:** Uygulanan kısa prosedür.
- **Sonuç:** Ölçümler ve gözlemler; yorumdan ayrı tutulur.
- **Karar / Sonraki adım:** Sonucun anlamı ve takip eden tek adım.

---

## DML-0001 - Donanım ve backend seçimi

- **Tarih:** 2026-10-16
- **Durum:** PASS
- **Amaç:** Yerel Qwen3 deneyleri için kullanılabilir donanımı ve ana backend'i belirlemek.
- **Ortam:** Windows; AMD Radeon RX 550X 4 GB; Intel UHD Graphics 770; Python 3.12.14.
- **Adımlar:** Windows video aygıtları ve mevcut Python araçları salt okunur olarak kontrol edildi.
- **Sonuç:** NVIDIA/CUDA aygıtı bulunmadı; yerel AMD GPU deneyleri için DirectML seçildi. CPU referans backend olarak tutuldu.
- **Karar / Sonraki adım:** İzole `.venv-directml` ortamını kur ve temel DirectML tensor testini çalıştır.

---

## DML-0002 - DirectML ortam kurulumu

- **Tarih:** 2026-10-16
- **Durum:** FAIL
- **Amaç:** İzole Python ortamında PyTorch DirectML cihazını doğrulamak.
- **Ortam:** `.venv-directml`; Python 3.12.14; PyTorch 2.4.1; torch-directml 0.2.5.dev240914; Transformers 5.20.0.
- **Adımlar:** Sanal ortamı oluştur; bağımlılıkları kur; DirectML üzerinde temel tensor toplama işlemi çalıştır.
- **Sonuç:** DirectML cihazında tensor toplama ve matris çarpımı geçti. Transformers 5.20.0, PyTorch >=2.6 istediği için model API'sini devre dışı bıraktı.
- **Karar / Sonraki adım:** Transformers'ı DirectML'nin PyTorch 2.4.1 sürümüyle uyumlu 4.x serisine sabitle.

---

## DML-0003 - Uyumlu Transformers kurulumu

- **Tarih:** 2026-10-16
- **Durum:** PASS
- **Amaç:** DirectML ve Transformers model API'sini aynı ortamda kullanılabilir hâle getirmek.
- **Ortam:** `.venv-directml`; Python 3.12.14; PyTorch 2.4.1+cpu; torch-directml 0.2.5.dev240914; Transformers 4.57.6.
- **Adımlar:** Transformers'ı 4.x serisine düşür; import ve DirectML tensor testini yeniden çalıştır.
- **Sonuç:** `pip check` bağımlılık hatası bulmadı. Transformers model API'si yüklendi; DirectML cihazındaki matris çarpımı sonlu ve beklenen sonucu verdi.
- **Karar / Sonraki adım:** Qwen3-0.6B ile logits, hidden state ve KV-cache smoke testi çalıştır.

---

## DML-0004 - Qwen3-0.6B white-box smoke testi

- **Tarih:** 2026-10-16
- **Durum:** PASS
- **Amaç:** Qwen3 model forward pass'inde DirectML üzerinden logits, tüm hidden state'ler ve KV cache elde edilebildiğini doğrulamak.
- **Ortam:** `.venv-directml`; model `Qwen/Qwen3-0.6B`; FP16; DirectML.
- **Adımlar:** Modeli indir ve yükle; kısa prompt ile tek forward pass çalıştır; tensor şekillerini ve NaN/Inf durumunu kaydet.
- **Sonuç:** Standart HTTPS yoluyla 1.50 GB ağırlık indirildi. `torch.inference_mode()` DirectML ile uyumsuz olduğu için `torch.no_grad()` kullanıldı. Forward pass geçti: logits `(1, 19, 151936)`, 29 hidden-state tensorü, son hidden state `(1, 19, 1024)`, 28 cache katmanı ve ilk key/value `(1, 8, 19, 128)`.
- **Karar / Sonraki adım:** Hedef Qwen3-4B modelini indir; bellek sınırlarını yükleme ve forward pass aşamalarında ayrı ayrı ölç.

---

## DML-0005 - Qwen3-4B indirme ve yükleme testi

- **Tarih:** 2026-10-16
- **Durum:** PLANNED
- **Amaç:** Hedef Qwen3-4B model ağırlıklarını yerel cache'e almak ve 4 GB DirectML aygıtındaki yükleme sınırını belirlemek.
- **Ortam:** `.venv-directml`; model `Qwen/Qwen3-4B`; DirectML.
- **Adımlar:** Disk alanını doğrula; ağırlıkları standart HTTPS yoluyla indir; model yükleme ile forward pass'i ayrı test et.
- **Sonuç:** Bekleniyor.
- **Karar / Sonraki adım:** Bellek sınırına göre DirectML, CPU veya katman bazlı hibrit çalışma yolunu seç.

---

## DML-0006 - Qwen3-0.6B forward-pass incelemesi

- **Tarih:** 2026-10-16
- **Durum:** PASS
- **Amaç:** Tek forward pass'in input embedding, hidden state, KV cache ve logits çıktılarını dışa aktarmak.
- **Ortam:** Qwen3-0.6B; DirectML; FP16; 19 token; prompt `What is 17 multiplied by 23?`.
- **Adımlar:** Input embedding ve model forward pass'i çalıştırıldı; ham vektörler, katman/token/cache istatistikleri ve histogramlar CSV olarak dışa aktarıldı; mimari ve dağılım SVG'leri üretildi.
- **Sonuç:** 28 decoder katmanı, 1024 hidden size ve 8 KV head doğrulandı. Input embedding varyansı `0.00066896`, son hidden-state varyansı `12.7990`; son hidden state şekli `(1, 19, 1024)`, her katmanın K/V şekli `(1, 8, 19, 128)`.
- **Karar / Sonraki adım:** Aynı sabit prompt üzerinde alignment matrisi $W_a$ öncesi/sonrası dağılım ve mesafe ölçümlerini ekle.

---

## DML-0007 - Qwen3-0.6B input-output alignment

- **Tarih:** 2026-10-16
- **Durum:** PLANNED
- **Amaç:** Makaledeki ridge-regularized kapalı form çözümle $W_a$ matrisini hesaplamak ve embedding residual'ındaki değişimi ölçmek.
- **Ortam:** `.venv-directml`; model `Qwen/Qwen3-0.6B`; DirectML matris biriktirme; CPU ridge solve.
- **Adımlar:** Kalibrasyon prompt'undan $\beta$ ölç; vocabulary'yi chunk'lara ayırarak normal denklem terimlerini biriktir; ridge sistemini çöz; alignment ve identity residual'larını karşılaştır.
- **Sonuç:** $\beta=173.7880$, aligned Frobenius residual `0.0004676`, identity residual `62938.93`, relative residual `7.43e-09`. Modelin input ve output embedding ağırlıkları bağlıdır (`tie_word_embeddings=true`); bu nedenle çözüm yaklaşık $I/\beta$ biçimindedir.
- **Karar / Sonraki adım:** Farklı ve daha zor bir prompt'un son hidden state'ine $W_a$ uygula; ham, aligned ve input dağılımlarını karşılaştır.

---

## DML-0008 - Alignment matrisini hidden state'e uygulama

- **Tarih:** 2026-10-16
- **Durum:** PLANNED
- **Amaç:** Kaydedilmiş $W_a$ matrisinin gerçek bir forward-pass hidden state'inin ölçeğini ve dağılımını input embedding uzayına ne ölçüde yaklaştırdığını görmek.
- **Ortam:** `.venv-directml`; model `Qwen/Qwen3-0.6B`; DirectML; `alignment-001/alignment_matrix.pt`.
- **Adımlar:** Daha zor bir modular arithmetic prompt'u çalıştır; $hW_a$ hesapla; raw/aligned/input özetlerini, histogramlarını ve sıralı-dağılım mesafelerini kaydet.
- **Sonuç:** Zor prompt 47 token üretti. Raw hidden standard deviation `3.3394` iken alignment sonrası `0.01922` oldu; input embedding standard deviation `0.02669`. L2 normu `732.77 → 4.216` değişti; input normu `5.855`. Sıralı marjinal dağılım mesafesi `2.0061 → 0.01085` ile yaklaşık 185 kat azaldı. Alignment, merkezi ölçeği input'a yaklaştırdı fakat varyans input'un yaklaşık `%51.8`'inde kaldı ve uç değerler input aralığından daha geniş kaldı.
- **Karar / Sonraki adım:** Qwen3-0.6B'nin tied embedding yapısı nedeniyle $W_a\approx I/\beta$ sonucunu scalar baseline ile açıkça karşılaştır; ardından ilk gerçek autoregressive latent step'i kur.

### Özel açıklama - Neden tam matris yerine önce scalar tuning?

Qwen3-0.6B `tie_word_embeddings=true` kullandığı için $W_{out}=W_{in}$ ve ridge çözümü yaklaşık $W_a=I/\beta$ biçimine indirgenir. Bu modelde rastgele $\lambda$ değiştirerek daha karmaşık bir matris üretmek, anlamlı alignment yerine embedding matrisinin düşük-eigenvalue yönlerini keyfî biçimde bastırabilir. En güvenli ilk ablation, hidden-state yönlerini koruyup yalnızca global ölçeği kalibrasyon ve ayrı validation prompt'larıyla ayarlamaktır.

---

## DML-0009 - Alignment scalar tuning

- **Tarih:** 2026-10-16
- **Durum:** PLANNED
- **Amaç:** Paper $1/\beta$ ölçeğini std, RMS ve middle-98% genişliği tabanlı adaylarla karşılaştırıp ayrı validation prompt'larında en kararlı ölçeği seçmek.
- **Ortam:** `.venv-directml`; model `Qwen/Qwen3-0.6B`; DirectML; dört calibration ve üç validation prompt'u.
- **Adımlar:** Calibration temsillerinden aday ölçekler üret; held-out prompt'larda std, RMS, merkezî genişlik ve sıralı marjinal mesafe skorlarını hesapla; en düşük skorlu ölçekle base $W_a$ matrisini yeniden ölçekle.
- **Sonuç:** `calibration_width` seçildi: scale `0.00710826`, effective beta `140.6815`, validation score `0.16644`. Üç held-out prompt ortalamasında std ratio `0.9467`, middle-98% width ratio `1.0016`, RMS ratio `0.9469` ve sıralı dağılım mesafesi `0.00795` elde edildi. Paper ölçeğinin skoru `0.70495`, std ratio'su `0.7664` ve width ratio'su `0.8108` idi.
- **Karar / Sonraki adım:** Tuning validation prompt'larında kararlı ve paper ölçeğinden belirgin biçimde daha dengeli bulundu. Beş aligned latent step sonrasında normal token decoding yapan ilk baseline karşılaştırmasına geç.

---

## DML-0010 - İlk autoregressive latent reasoning testi

- **Tarih:** 2026-10-16
- **Durum:** PASS
- **Amaç:** Explicit thinking kapalıyken direct answer, beş aligned latent step ve beş görünür text-reasoning step koşullarını aynı görevlerde karşılaştırmak.
- **Ortam:** `.venv-directml`; model `Qwen/Qwen3-0.6B`; DirectML; tuned alignment effective beta `140.6815`.
- **Adımlar:** Qwen thinking modunu üç koşulda da kapat. Direct koşul yalnızca 24 cevap tokenı alır. Latent koşul aynı cevap bütçesinden önce beş aligned hidden-state adımı kullanır. Text koşulu `STEP 1`-`STEP 5` biçiminde en fazla 192 görünür reasoning tokenı ve final cevap üretir. Görev havuzu ayrı modülde tutulur; ilk smoke test yalnızca `crt-001` görevini çalıştırır.
- **Sonuç:** Üç koşul da `crt-001` görevinde yanlış cevap verdi. Direct koşul 4 token ve `2.23 s` içinde `FINAL: 1` üretti. Beş latent-step koşulu `15.59 s` sürdü, 24-token cevap bütçesini tüketti ve final cevap yerine sorunun bir bölümünü tekrar etti. Beş text-step koşulu `91.79 s` sürdü, 192 token bütçesini tüketti; beş adım etiketini üretti fakat yalnızca modulo-5 alt problemine kadar ilerledi ve `FINAL:` üretmedi. Latent aligned std değerleri adımlar boyunca `0.02899-0.03437` aralığında kaldı; sayısal patlama gözlenmedi.
- **Karar / Sonraki adım:** Sonuç doğruluk üstünlüğü göstermedi. Text koşulunun final cevap üretmesine yetecek kontrollü bütçe sağlanmalı; latent koşulda ilk üretilen tokenlar ve logits incelenerek soru tekrarına neden olan temsil davranışı teşhis edilmeli. Ardından daha büyük görev setine geçmeden aynı tek soru yeniden çalıştırılmalı.

### İlk çalıştırma notu

- Direct ve beş latent step aşamaları tamamlandı. Kullanıcı, DirectML CPU-fallback uyarısını paylaşmak için text-reasoning aşamasında çalıştırmayı kendisi durdurdu; görülen `KeyboardInterrupt` bir model veya alignment hatası değildir.
- `aten::std.correction` DirectML üzerinde CPU fallback uyarısı verdi; bu doğruluk hatası değildi fakat ölçüm kodu istatistikleri açıkça CPU'ya taşıyacak şekilde düzeltildi.
- Text budget `192` token olarak korundu. Her reasoning adımı en fazla 12 kelimeyle sınırlandı; tamamlanmış `FINAL:` cevabında erken durdurma ve 16 token aralıklarla terminal ilerleme mesajı eklendi.

### Sonuç değerlendirmesi

- Deney hattı üç koşulu başarıyla tamamladı; `PASS` yalnızca mekanik çalışmayı ifade eder, latent reasoning hipotezinin doğrulandığını ifade etmez.
- Text koşulu için `format_compliant` hesabının yalnızca beş step etiketini kontrol ettiği fark edildi. `FINAL:` varlığı da zorunlu olacak şekilde düzeltildi; mevcut satır gerçekte format-compliant değildir.
- Beş latent adımın aligned aktivasyon ölçeği kararlı kaldı. Buna rağmen decoding'in prompt tekrarına kayması, dağılım ölçeği uyumunun tek başına semantik reasoning başarısı sağlamadığını gösterir.

---

## DML-0011 - Basitleştirilmiş görev ve latent trajectory teşhisi

- **Tarih:** 2026-10-16
- **Durum:** PASS
- **Amaç:** Daha yönetilebilir iki işlemli bir problemde direct, 1/3/5 latent step ve serbest text-reasoning koşullarını karşılaştırmak; latent sapmanın başladığı adımı belirlemek.
- **Ortam:** `.venv-directml`; Qwen3-0.6B; DirectML; tuned alignment effective beta `140.6815`; explicit thinking kapalı.
- **Adımlar:** `discount-001` görevini kullan; text reasoning'i adım sayısına zorlamadan doğal görünür chain-of-thought üretmesine izin ver ve yalnızca 512-token güvenlik tavanı koy; aynı latent trajectory'nin 1., 3. ve 5. adımlarından ayrı cevap decode et; her latent adımda top-5 token, entropy, ardışık hidden cosine, std ve norm kaydet.
- **Sonuç:** Text reasoning doğru denklemi kurup `48` sonucunu buldu (`203 token`, `96.84 s`) fakat `Final Answer: \\boxed{48}` biçimi katı evaluator tarafından yanlış olarak işaretlendi. Direct koşul `FINAL: <` üretirken erken-durdurma regex'i hatalı tetiklendi. Latent 1 step `42`, latent 3/5 step `56` sonucuna yöneldi; shipping çıkarımını koruyamadı. Latent step 1 top tokenları `The/Let/Final/To/FINAL` iken step 2'de `:` tokenı `0.9973` olasılığa ve entropy `0.0244` değerine çöktü. Step 3'te `:` ile Çince `原`, step 4-5'te `original/原` öne çıktı. Ardışık hidden cosine değerleri `0.480, 0.565, 0.852, 0.949`; trajectory ilk iki geçişte keskin değişip sonra bozuk bir örüntüye yakınsadı. Aligned std `0.02695-0.03180` aralığında kararlı kaldı.
- **Karar / Sonraki adım:** Dağılım ölçeği stabil olduğu hâlde semantik drift step 2'de başlıyor. Exact-format prompt ve parser düzeltildi. Bir sonraki latent ablation'da doğrudan replacement yerine residual/gated update denenmeli ve step-2 token çöküşünün azalıp azalmadığı ölçülmeli.

### Evaluator düzeltmesi

- Prompt'taki literal `<answer>` yer tutucusu kaldırıldı ve görev cevabını sızdırmayan `FINAL: 123` biçim örneği eklendi.
- Erken durdurma artık yalnızca `FINAL:` sonrasında gerçek sayısal cevap oluştuğunda tetiklenir.
- Esnek evaluator `Final Answer: \\boxed{48}` gibi son bölümlerdeki doğru sayıyı kabul eder; ayrıca beklenen cevabın metnin herhangi bir yerinde bulunması ayrı tanı alanı olarak kaydedilir.
- Ham `latent-reasoning-002` CSV dosyası yeniden yazılmadı; text sonucu bilimsel yorumda semantik olarak doğru, format bakımından uyumsuz kabul edilmelidir.

### Resmî LatentMAS reposuyla yöntem karşılaştırması

- Resmî implementasyon, $W_a=(W_{out}^{T}W_{out}+10^{-5}I)^{-1}W_{out}^{T}W_{in}$ matrisini kuruyor; fakat makaledeki sabit $1/\beta$ çarpanını doğrudan kullanmak yerine her aligned latent vektörü çalışma anında input embedding satırlarının ortalama L2 normuna ayrı ayrı ölçekliyor.
- Prompt ilk forward pass'te KV-cache'e dönüştürülüyor. Her latent adımda yalnızca son hidden state hizalanıp tek bir yeni `inputs_embeds` öğesi olarak mevcut cache'e ekleniyor; böylece cache uzunluğu her latent adımda bir artıyor.
- Yöntem esas olarak tek-agent cevap üretimi değil, çok-agent bir zincir olarak uygulanıyor: uzman agent'lar latent adımlar ve KV-cache biriktiriyor, son `judger` agent ise kendi prompt'unu bu aktarılmış cache ile birlikte kullanarak görünür cevabı üretiyor.
- `latent_space_realign` kapalı olduğunda dahi matris identity yapılıyor, ancak latent vektörün hedef norma getirilmesi devam ediyor. Tied embedding kullanan Qwen modellerinde matris zaten yaklaşık identity olduğundan, pratikte belirleyici işlem sabit global beta değil bu adım-başına norm eşlemesi olabilir.
- Resmî deneyler ağırlıklı olarak Qwen3-4B/8B/14B, görev bazında ayarlanan `0-80` latent adım ve çok-agent roller kullanıyor. Bizim Qwen3-0.6B, beş adım, tek-agent ve greedy decoding deneyimiz mekanizmayı teşhis eden küçük bir ablation'dır; makaledeki tam başarı iddiasının birebir replikasyonu değildir.

### Çıktılarımızdan üç cümlelik sonuç

Qwen3-0.6B üzerinde tuned alignment, latent vektörlerin ölçeğini input embedding aralığında kararlı tuttu; ancak bu sayısal uyum doğru reasoning sağlamadı.
İlk latent adım anlamlı cevap-başlangıcı tokenlarına yönelirken ikinci adım `:` tokenına `%99,73` olasılıkla çöktü ve sonraki adımlar `original/原` çevresinde semantik drift ve stagnation gösterdi.
Serbest text reasoning doğru `48` sonucunu bulurken latent 1/3/5 koşulları `42` veya `56`ya yöneldi; dolayısıyla mevcut sabit-beta, tek-agent implementasyonumuzda gözlenen ana sorun norm patlaması değil, latent trajectory'nin semantik olarak korunamamasıdır.

---

## DML-0012 - Qwen3-4B repository-style latent reasoning

- **Tarih:** 2026-10-16
- **Durum:** PLANNED
- **Amaç:** Qwen3-4B üzerinde modele özel tam alignment matrisi, adım-başına norm eşleme, incremental KV-cache ve ayrı judger ile resmî implementasyona daha yakın bir latent reasoning testi yapmak.
- **Ortam:** `.venv-directml`; `Qwen/Qwen3-4B`; DirectML; 4B modelinden üretilecek $W_a$.
- **Görev:** Bir siparişin sabah `3/8`i, öğleden sonra 45 ek ürün tamamlandığında toplam `3/4`ü bitmiş oluyor; tam sipariş büyüklüğü soruluyor ve doğru cevap `120`.
- **Kontroller:** Aynı soru için gizli direct answer, 10 latent step + ayrı judger ve serbest text reasoning karşılaştırılacak.
- **Kaydedilecekler:** Accuracy ve ham cevaplara ek olarak her latent adımın cache uzunluğu, normu, standard deviation değeri, entropy'si, top tokenları ve ardışık hidden cosine değeri CSV olarak saklanacak.
- **Karar:** Qwen3-0.6B alignment matrisi boyut ve model kimliği nedeniyle kabul edilmeyecek; deney yalnızca Qwen3-4B'den hesaplanan matrisle başlayacak.

### İlk çalıştırma notu

- Qwen3-4B checkpoint'leri başarıyla yüklendi, ancak FP16 model DirectML aygıtına taşınırken ek `49.807.360` bayt ayrılamadığı için VRAM hatası oluştu.
- Hata alignment matematiğinden önce gerçekleşti: yaklaşık 8 GB FP16 ağırlık, 4 GB RX 550X VRAM'ine sığmıyor. İndirilmiş olması modelin GPU'da çalışabileceği anlamına gelmiyor.
- Alignment aracı CPU FP16 ve resmî repo formülünü destekleyecek şekilde güncellendi. Resmî formülde explicit $1/\beta$ yoktur; çalışma anındaki adım-başına norm eşleme global ölçeği zaten giderir.
- Bu donanımda Qwen3-4B white-box latent forward pass de CPU üzerinde denenmelidir; DirectML seçeneği yeni donanım veya ayrıca doğrulanmış offload/quantization yolu olmadan kullanılmamalıdır.

---

## DML-0013 - Qwen3-0.6B repository-style latent reasoning

- **Tarih:** 2026-10-16
- **Durum:** PASS
- **Amaç:** Tam alignment matrisi, adım-başına hedef norm, incremental KV-cache ve ayrı judger kullanarak önceki tek-agent latent testini resmî repo akışına yaklaştırmak.
- **Ortam:** Qwen3-0.6B; DirectML; FP16; `alignment-001/alignment_matrix.pt`; 10 latent adım; explicit thinking kapalı.
- **Görev:** Sabah siparişin `3/8`i, öğleden sonra 45 ek ürün tamamlandığında toplam `3/4`ü bitmiştir. Doğru denklem $3x/8+45=3x/4$, doğru cevap `120`dir.
- **Sonuç:** Direct ve latent+judger koşulları dört token içinde aynı yanlış `FINAL: 1` cevabını üretti. Serbest text reasoning problemi yanlış yorumlayıp $3x/8+45+3x/4=x$ denklemini kurdu ve `360` sonucuna ulaştı. Üç koşulun doğruluğu da `0/1` oldu.
- **Latent trajectory:** Cache uzunluğu beklendiği gibi her adımda `95`ten `105`e çıktı. Aligned L2 normu bütün adımlarda hedef değer `0.925069` ile eşleşti ve aligned std yaklaşık `0.02890` kaldı; norm eşleme mekanik olarak doğru çalıştı. Top-token izi `We → ’s → 工作 → completed → 完成了 → 了 → 3 → 3 → 3 → 3` oldu. Önceki `:` tokenına `%99,73` çöküş tekrarlanmadı, ancak temsil soru kelimelerini taklit eden çok dilli bir örüntüye kaydı.
- **Dinamik:** İlk üç geçişin hidden cosine değerleri `0.181`, `0.019`, `0.586` ile kararsızdı; sonraki değerler `0.925`, `0.866`, `0.961`, `0.981`, `0.981`, `0.977` ile yüksek benzerlikli bir attractor'a yaklaştı. Son adımlarda entropy `2.05`ten `4.05`e yükselirken `3` tokenının olasılığı `%50,9`dan `%29,1`e düştü; trajectory kararlı fakat belirgin bir çözüme odaklanmış değildi.
- **Yorum:** Repo tarzı normalizasyon ve incremental cache sayısal patlamayı ve eski tek-token çöküşünü düzeltti, fakat Qwen3-0.6B bu latent bilgiyi çözüm taşıyan bir temsile dönüştüremedi. Judger'ın direct koşulla birebir aynı cevabı vermesi, aktarılan cache'in bu görevde kullanılabilir reasoning bilgisi sağlamadığını gösterir.
- **Karar / Sonraki adım:** 0.6B üzerinde daha fazla hiperparametre araması yerine Qwen3-1.7B'ye geçmek daha değerlidir. Aynı görev ve aynı protokol korunarak model ölçeğinin latent trajectory ve judger doğruluğuna etkisi karşılaştırılmalıdır.

---

## DML-0014 - Qwen3-1.7B model hazırlığı

- **Tarih:** 2026-10-16
- **Durum:** FAIL
- **Amaç:** Qwen3-0.6B ile aynı deney protokolünü koruyarak model ölçeğinin latent trajectory ve judger doğruluğuna etkisini ölçmek.
- **Model:** `Qwen/Qwen3-1.7B`; Hugging Face varsayılan cache konumu kullanılacak.
- **İlk kontrol:** Model indirildikten sonra DirectML FP16 yükleme ve kısa white-box forward pass ayrı bir smoke test olarak çalıştırılacak. Bu kontrol geçmeden alignment veya latent reasoning başlatılmayacak.
- **Bellek riski:** FP16 ağırlıkların teorik boyutu yaklaşık 3.4 GB olduğundan 4 GB VRAM'de framework overhead'i ve aktivasyonlar için çok az alan kalır. Modelin sığacağı varsayılmayacak; kısa context ile ölçülecek.
- **Sonuç:** Model DirectML aygıtına taşınırken ek `25.165.824` bayt ayrılamadı ve VRAM hatası oluştu. KV-cache veya latent rollout başlamadan kapasite sınırına ulaşıldı.
- **Karar:** Qwen3-1.7B mevcut 4 GB aygıtta kullanılmayacak; daha küçük Qwen2.5-1.5B-Instruct ile devam edilecek.

---

## DML-0015 - Qwen2.5-1.5B model hazırlığı

- **Tarih:** 2026-10-16
- **Durum:** FAIL
- **Amaç:** Qwen3-0.6B'den daha yüksek kapasiteli fakat 4 GB DirectML aygıtına sığabilecek bir white-box ara model belirlemek.
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct`; FP16 ağırlık dosyası yaklaşık 3.09 GB.
- **İndirme:** Model standart HTTPS yoluyla indirildi. Kontrollü ağda Xet/CAS yolu yaklaşık `40 KB/s` hızında kaldığı için geçici `HF_HUB_DISABLE_XET=1` ayarı kullanıldı; standart HTTPS normal indirme hızına ulaştı.
- **Sonraki adım:** Kısa DirectML smoke testiyle model yükleme, logits, tüm hidden state'ler ve KV-cache erişimini doğrula.
- **Sonuç:** Model DirectML aygıtına yüklenirken ek `466.747.392` bayt, yaklaşık `445 MiB`, ayrılamadı. Forward pass, hidden-state extraction ve KV-cache üretimi başlamadan VRAM sınırına ulaşıldı.
- **Karar:** Qwen2.5-1.5B-Instruct mevcut 4 GB DirectML aygıtında FP16 white-box deney için kullanılmayacak. Sonraki aday yaklaşık 1B veya daha küçük olmalı; quantized black-box çalıştırmanın latent injection gereksinimini karşılamadığı unutulmamalıdır.

---

## DML-0016 - Qwen3-0.6B latent reasoning kurtarma operasyonu

- **Tarih:** 2026-10-16
- **Durum:** PARTIAL / NEGATIVE
- **Amaç:** Qwen3-0.6B hakkında kapasite yetersizliği sonucuna varmadan önce resmî repoya daha yakın kalan kritik bileşenleri birlikte ve önceden belirlenmiş koşullarla sınamak.
- **Görev seçimi:** `discount-001`, `rate-001`, `fraction-001`, `production-001` ve `probability-001` olmak üzere beş görev kullanılacak. Bunlardan yalnızca ilkinin daha önce görünür reasoning ile çözüldüğü biliniyor; diğerleri modelin gerçek sınırını görmek için önceden sabitlendi.
- **Alignment:** Explicit $1/\beta$ içermeyen resmî repo formülüyle yeni $W_a$ hesaplanacak; her latent adım ayrıca input embedding ortalama L2 normuna getirilecek.
- **Reasoning başlangıcı:** Her expert prompt'u `<think>` suffix'iyle latent rollout'a sokulacak. Böylece ilk hidden state normal cevap başlangıcı yerine modelin reasoning kipinden alınacak.
- **Agent zinciri:** `analyst → verifier → critic → judger`; üç expert aynı soruya farklı rol prompt'larıyla bakacak ve KV-cache replace edilmeden sıradaki agente aktarılacak.
- **Sweep:** Latent step sayıları önceden `1, 5, 10, 20, 40`; sampling seed'leri `11, 22, 33` olarak sabitlendi. Judger decoding `temperature=0.7`, `top_p=0.95` kullanacak.
- **Kontroller:** Aynı seed'lerle direct sampling ve serbest text reasoning sonuçları kaydedilecek. Model belirli bir cevap formatına zorlanmayacak; bütün ham metinler saklanacak.
- **Tanılar:** Her expert ve latent adım için cache uzunluğu, hidden/aligned norm, standard deviation, entropy, top token ve ardışık hidden cosine kaydedilecek.
- **Dürüstlük ölçütü:** Otomatik değerlendirme yalnızca beklenen cevabın metinde geçip geçmediğini yardımcı tanı olarak işaretleyecek; bunu doğruluk skoru saymayacağız. Nihai değerlendirme ham cevaplar okunarak elle yapılacak. Sonuç olumsuzsa prompt, seed veya değerlendirme sonradan değiştirilerek başarı üretilmeye çalışılmayacak; değişiklik ancak yeni ve ayrı bir deney kimliğiyle yapılacak.
- **Başarı yorumu:** Latent koşulun faydalı sayılması için en az bir step ayarında direct kontrolden daha yüksek tekrarlanabilir doğruluk göstermesi gerekir. Yalnızca normların stabil kalması reasoning başarısı kabul edilmeyecek.

### Protokol revizyonları

- İlk beş soruluk koşu süre kısıtı nedeniyle kullanıcı isteğiyle sonuç yazılmadan durduruldu ve tek soruya indirildi; diğer deney koşulları korunmuştur.
- `discount-001` serbest direct kontrolde seed `11`, `22` ve `33` için üç kez de doğru `48` üretti. Bu görev ayırt edici olmadığı için devam eden koşu sonuç yazılmadan durduruldu.
- Nihai kurtarma görevi olarak `algebra-001` seçildi: iki zaman noktası ve iki bilinmeyenli denklem gerektirir, fakat daha önce tüm koşulların başarısız olduğu CRT görevi kadar ağır değildir. Step sweep, expert rolleri, sampling ayarları ve seed'ler değiştirilmedi.
- Model cevapları biçim veya kısa token bütçesiyle sınırlandırılmayacak; `1024` token yalnızca runaway güvenlik tavanıdır ve normal bitiş EOS ile belirlenir.
- `algebra-001` ilk koşusunda direct seed `11`, doğru denklemleri kurmasına rağmen $A-4=2B-8$ ifadesinden yanlışlıkla $A=2B+4$ çıkararak $68/3$ sonucuna ulaştı; bu gerçek bir reasoning hatasıdır. Koşu daha sonra seed `22` çıktısındaki `✅` karakterinin Windows `cp1254` konsoluna yazılamaması nedeniyle durdu. Terminal çıktısı güvenli replacement moduna, artefact yazımı da her cevap sonrası checkpoint düzenine geçirildi; deney aynı önceden belirlenmiş koşullarla yeniden başlatılacak.
- Tekrarlanan direct kontrol seed `11/22/33` için sırasıyla yanlış `68/3`, doğru `20`, doğru `20` üretti; elle direct skor `2/3` oldu. Text seed `11` yanlış `32` üretti. Kullanıcının zaman kısıtı nedeniyle text seed `22/33`, latent seed `22/33` ve latent step `20/40` çalıştırılmadan bırakıldı. Bu eksik kapsam nihai yorumda hatırlatılmalıdır.

### Tamamlanan latent sonuçları

- Zaman kısıtı nedeniyle yalnızca seed `11` ve latent step `1/5/10` tamamlandı. Araç durdurma isteği işlenmeden önce üç koşulu da bitirdi; yeni bir koşu başlatılmadı.
- **1 step + 3 expert:** Judger 814 token üretti ve sonunda `Ada is 20` dedi. Ancak ikinci koşulda “in eight years” ifadesini yanlışlıkla `A+4` ve `B+4` olarak kurdu; ardından deneme yoluyla sunduğu `Ben=16, Ada=20` çifti ilk koşulu sağlamaz. Beklenen sayı metinde geçse de çözüm tutarsız ve doğru cevap tesadüfidir; manuel değerlendirme **yanlış**.
- **5 step + 3 expert:** Judger tek token içinde EOS üretti ve görünür cevap vermedi; manuel değerlendirme **yanlış**.
- **10 step + 3 expert:** Judger yalnızca soruyu yeniden ifade etti, çözüm veya cevap vermedi; manuel değerlendirme **yanlış**.
- **Manuel karşılaştırma:** Direct `2/3`; text reasoning tamamlanan seed `11` için `0/1`; latent seed `11` üzerindeki üç step ayarı `0/3`. Farklı step ayarları bağımsız seed tekrarı değildir, bu nedenle latent `0/3` bir accuracy tahmini olarak genellenmemelidir.
- **Trajectory tanısı:** Alignment her adımda L2 normunu yaklaşık `0.925069` hedefinde tuttu. Buna karşın 5 ve 10-step akışlarında top-token projeksiyonları Rusça/Arapça parçalara kaydı; verifier ve critic adımlarında ardışık hidden cosine değerleri yaklaşık `0.99-0.997` düzeyine çıkarak yüksek benzerlikli fakat faydasız attractor davranışı gösterdi.
- **Sonuç:** `<think>`, official alignment, adım-başına norm, üç expert, incremental KV-cache ve repo sampling ayarları bu tamamlanan sınırlı koşullarda Qwen3-0.6B'ye reasoning avantajı sağlamadı. Sayısal stabilite korunurken semantik bilgi bozuldu veya judger tarafından kullanılamadı.
- **Eksik kalanlar:** Text seed `22/33`, latent seed `22/33` ve latent step `20/40`. Bunlar çalıştırılmadığı için geniş kapsamlı model hükmü verilemez; sonuç yalnızca tamamlanan kurtarma koşulları için negatiftir.

### DML-0017 - Tam karşılaştırma protokolü

- **Tarih:** 2026-10-17
- **Durum:** PLANNED
- **Araştırma sorusu:** Aynı Qwen3-0.6B modeli ve aynı altı matematik görevi üzerinde direct cevap, görünür text reasoning ve çok-agent latent KV-cache zinciri arasında doğruluk, çıktı maliyeti ve kararlılık farkı var mı?
- **Görevler:** Önceden seçilen beş göreve, direct kontrolde `2/3` başarıyla ayırt edici olduğu görülen `algebra-001` eklendi; toplam altı görev kullanılacak.
- **Ana yöntem ablasyonu:** `direct` ile tek-agent tabanı, `text_reasoning` ile görünür reasoning kontrolü, `latent` ile `analyst → verifier → critic → judger` zinciri karşılaştırılacak.
- **Latent bütçe ablasyonu:** Her expert için latent adım sayısı `1, 5, 10, 20, 40`; tüm koşullarda sampling seed'leri `11, 22, 33` olacak.
- **Sabit tutulanlar:** Aynı model, tokenizer, görev metni, resmî alignment matrisi, adım-başına embedding norm eşleme, incremental KV-cache, `temperature=0.7` ve `top_p=0.95`.
- **Thinking kararı:** Qwen chat template'i `enable_thinking=False` kullanacak ve hiçbir agente literal `<think>` suffix'i eklenmeyecek. Resmî repo bunu opsiyonel `--think` bayrağıyla açmaktadır; kapalı koşul da resmî implementasyonun desteklediği bir yoldur. Böylece bu test, özel bir reasoning tetikleyicisini latent mekanizmayla karıştırmayacak. `<think>` etkisi gerekirse ayrı bir deney kimliğiyle sınanacak.
- **Çıktı sınırı:** `1024` token yalnızca runaway güvenlik tavanıdır; beklenen normal bitiş EOS'tur. Cevaplar özel bir final formatına zorlanmayacak ve doğruluk ham metin okunarak elle değerlendirilecek.
- **Planlanan görseller:** yöntem bazında manuel doğruluk tablosu/grafiği, latent step–accuracy eğrisi, görev×yöntem sonuç matrisi, üretilen token ve süre karşılaştırması; tanı verisi elverirse cosine/entropy/top-token trajectory grafikleri.
- **Kapsam revizyonu:** İlk tam koşu direct ve text fazlarını tamamladıktan sonra latent `discount-001` görevinin 10-step koşusunda durduruldu. Hesap maliyeti nedeniyle kullanıcı kararıyla latent sweep `1, 5, 10` olarak daraltıldı; `20/40` çalıştırılmayacak. Tamamlanan direct/text sonuçları ve kesintiden önceki latent kayıtları ayrı snapshot dosyalarında korunmuştur. Temiz latent-only koşu ayrı klasörde altı görev, üç seed ve `1/5/10` adımlarıyla yeniden başlatılacaktır.

#### Resmî repodan alınan parçalar ve bilinçli farklar

- **Benimsendi:** Aynı model ailesi içinde tüm katmanların KV-cache'ini agentlar arasında biriktirme; her agent prompt'unu mevcut cache üzerine işleme; aligned son hidden state'i tek bir `inputs_embeds` pozisyonu olarak autoregressive geri besleme; final cevabı ayrı Judger ile decode etme.
- **Benimsendi:** $W_a=(W_{out}^{T}W_{out}+10^{-5}I)^{-1}W_{out}^{T}W_{in}$ formu, her latent vektörü input embedding satırlarının ortalama L2 normuna getirme ve `temperature=0.7`, `top_p=0.95` sampling ayarları.
- **Farklı:** Resmî zincir `Planner → Critic → Refiner → Judger`; bizim rollerimiz küçük matematik görevlerinde hatayı görünür biçimde ayırmak için `Analyst → Verifier → Critic → Judger`. Bu yüzden deney yöntem replikasyonu değil, mekanizma odaklı küçük ölçekli bir uyarlamadır.
- **Farklı:** Resmî benchmarklar GSM8K/AIME/GPQA gibi veri kümeleri ve çoğunlukla 4B–14B modeller kullanır; biz VRAM sınırı nedeniyle 0.6B modelde altı yerel görev çalıştırıyoruz. Sonuçlar paper accuracy değerlerinin replikasyonu sayılmayacak.
- **Farklı:** Resmî kodun `--latent_space_realign` ve `--think` seçenekleri hiperparametredir. Biz alignment'ı sabit açık, `<think>` prefix'ini sabit kapalı tutuyoruz; dolayısıyla alignment-on/off veya think-on/off bileşen ablasyonu bu koşunun kapsamı değildir.
- **Farklı:** Resmî evaluator veri kümesine özgü final-answer extraction yapar. Biz küçük modelin biçim uyumsuzluğuna karşı ham çıktıyı koruyup manuel semantik doğrulama yapacağız; `answer_mentioned` yalnızca yardımcı sinyaldir.

### DML-0017 sonuçları

- **Durum:** COMPLETE / NEGATIVE FOR ACCURACY
- **Tamamlanan kapsam:** Altı görev × üç seed için direct, text reasoning ve expert başına `1/5/10` latent adım koşulları tamamlandı. Toplam 90 görünür cevap manuel değerlendirildi.
- **Manuel doğruluk:** Direct `14/18` (%77,8), text reasoning `15/18` (%83,3), latent-1 `11/18` (%61,1), latent-5 `13/18` (%72,2), latent-10 `13/18` (%72,2).
- **Maliyet:** Ortalama görünür çıktı/süre direct için `251 token / 125,5 sn`, text için `322 / 160,7 sn`, latent-1 için `257 / 135,5 sn`, latent-5 için `218 / 121,1 sn`, latent-10 için `223 / 130,5 sn` oldu. Latent-5 text reasoning'e göre yaklaşık %32 daha az görünür token ve %25 daha az süre kullandı, fakat accuracy 11,1 yüzde puan düştü.
- **Step ablasyonu:** `1 → 5` latent adım doğruluğu `11/18 → 13/18` artırdı; `5 → 10` ek doğruluk sağlamadı. Bu koşuda daha fazla latent adım monoton iyileşme üretmedi.
- **Görev kırılımı:** Latent yöntem discount/rate/probability görevlerinde kararlıydı; production görevinde en iyi `1/3`, algebra görevinde en iyi `1/3` kaldı. Text reasoning algebra için `3/3` ile açıkça daha güçlüydü.
- **Trajectory:** Aligned L2 normu yaklaşık `0.925069` değerinde stabil kaldı. 10-step Critic hidden cosine değeri step 4'te yaklaşık `0.91`, step 9–10'da yaklaşık `0.96` oldu; buna rağmen accuracy 5-step'in üzerine çıkmadı. Sayısal yakınsama doğru reasoning anlamına gelmedi.
- **Evaluator doğrulaması:** Otomatik `answer_mentioned` latent koşullarını `8/18`, `10/18`, `9/18` sayarken manuel sonuçlar `11/18`, `13/18`, `13/18` oldu. Başlıca neden LaTeX `\frac{3}{28}` biçiminin kaçırılmasıdır; otomatik sayı eşleme accuracy olarak kullanılmamalıdır.
- **Sonuç:** Qwen3-0.6B üzerinde repo tarzı mekanizma teknik olarak çalıştı ve latent-5 bir miktar hız/çıktı tasarrufu sundu; fakat direct veya text reasoning accuracy'sini geçmedi. Bu, mevcut model ve küçük görev seti için olumsuz accuracy sonucudur; daha büyük modeller hakkındaki paper iddiasının doğrudan replikasyonu veya reddi değildir.
# 2026-10-22 — Qwen3-8B aktarımı ve zor suite hazırlığı

- Masaüstündeki gerçek `experiments` klasöründeki 90 dosya SHA-256 kontrolüyle CUDA worktree'sine birleştirildi; kaynak klasör korunmuştur.
- Qwen3-8B `full-tasks-001` koşusu yarım kalmıştır: direct 24/24, visible text 24/24, latent koşullar ise toplam 46/72 satıra ulaşmıştır. Bu nedenle dosya final karşılaştırma değil, kurtarılmış ara sonuçtur.
- Tamamlanan basit görevlerde direct ve text koşulları beklenen cevabı 21/24 satırda düz metin eşleyiciyle yakaladı. Kaçan üç satırın tamamı doğru `3/28` cevabını LaTeX `\frac{3}{28}` biçiminde verdi; bu, `answer_mentioned` alanının doğruluk ölçütü olarak kullanılamayacağını tekrar gösterdi.
- Tamamlanan latent satırlarında cevaplar basit görevlerde direct/text ile büyük ölçüde aynı kaldı; bu ara koşu latent yöntemin üstünlüğünü göstermiyor. Ayrıca koşu eksik olduğu için yöntemler arasında nihai accuracy karşılaştırması yapılmamalıdır.
- Yeni varsayılan protokol seed sweep yerine greedy tek koşu, 10 daha zor ve yeniden yazılmış görev, latent adım sweep'i `1/5/10`, ayrıntılı süre ve token muhasebesi kullanır.
- Qwen3-8B alignment matrisleri yaklaşık 64 MiB olduğu için `.pt` artefact'ları Git LFS kapsamına alındı.
- Validity kontrolü sonrasında sweep'e `latent-0` eklendi. Bu koşul expert prompt'ları ve KV aktarımını koruyup latent vektör eklemediği için latent adımın etkisini prompt/cache etkisinden ayırır.
- Direct prompt kısa ve doğrudan cevap isteyecek şekilde text reasoning prompt'undan ayrıştırıldı; katı bir final-answer formatı zorunlu tutulmadı.

