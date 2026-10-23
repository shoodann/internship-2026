# Latent Collaboration in Multi-Agent Systems — Sunum Notları

15 dakikalık anlatım için düzenlendi. **Slaytta** bölümleri ekranda kalacak kısa içerik; **Anlatım** bölümleri konuşma notlarıdır. Görsel önerileri üretilecek slaytların taslağıdır. Ekler süreye dahil değildir.

## 1. Aynı dili konuşmak zorunda mıyız? — 1 dakika

**Slaytta:** İnsan dili → modelin iç temsili → insan dili. Ortadaki iki model doğrudan haberleşebilir mi?

**Anlatım:** Çoklu Ajan Sistemleri, Büyük Dil Modellerini bağımsız ve tekil akıl yürütme araçları olmaktan çıkarıp sistem düzeyinde koordineli bir zekâ yapısına dönüştürüyor. Doğal dil tabanlı iletişim yorumlanabilirlik açısından makul bir seçenek. Peki daha iyi bir yol var mı?

Bizler LLM’lerle kendi dilimizde anlaşıyoruz ama onlar içeride çok boyutlu sayısal temsillerle çalışıyor. Örneğin Qwen3-8B’de hidden dimension 4096. Bu boyut bütün 8B modeller için aynı olmak zorunda değil. Bir token da mutlaka bir hece değil; kelime, kelime parçası veya başka bir sembol olabilir.

İçerideki zengin temsilden bir token seçildiğinde, bütün iç durum dışarı aktarılmış olmuyor. Peki modeller birbirleriyle haberleşirken bu temsilleri sürekli yazıya dökmek zorunda mı?

## 2. LatentMAS’ın önerisi — 45 saniye

**Slaytta:** Latent reasoning + latent working memory. Training-free.

**Görsel:** Makale Figure 3’ün sadeleştirilmiş hâli; şimdilik ayrıntılara girme.

**Anlatım:** İnceleyeceğimiz makale Latent Collaboration in Multi-Agent Systems. Elimizdeki sürüm ICML 2026 künyesi taşıyor; Princeton, Stanford ve UIUC araştırmacıları tarafından hazırlanmış.

Önerileri şu: Ajanlar önce kendi içlerinde metne çıkmadan latent düşünceler üretsin, sonra bu hesaplamaların çalışma belleğini bir sonraki ajana aktarsın. Sadece son ajan cevabı metin olarak üretsin. Bunu mevcut model ağırlıklarını ek eğitime sokmadan yapıyorlar.

## 3. Tasarım uzayı: ne, nereye, nasıl? — 1 dakika

**Slaytta:** Üç soru ve LatentMAS’ın seçimi:

| Soru | Seçeneklerden örnekler | LatentMAS |
|---|---|---|
| Ne gönderiliyor? | Embedding, hidden state, KV-cache | Katman bazlı KV-cache |
| Nereye bağlanıyor? | Giriş, ara katman, karşılık gelen katman | Karşılık gelen katman |
| Nasıl dahil ediliyor? | Diziye ekleme, toplama, cross-attention | Geçmiş KV olarak ön ekleme |

**Anlatım:** Latent communication’ı üç soruyla düşünebiliriz: Ne gönderilecek, nereye bağlanacak, alıcının hesaplamasına nasıl dahil edilecek? Bu benim konuyu düzenlemek için kullandığım bir tasarım haritası; makalenin kanıtladığı bir sınıflandırma değil.

LatentMAS’ın tercihi KV-cache. Çünkü sonraki ajanın attention hesabında kullanabileceği hazır geçmişi taşıyor. Bunun karşılığında payload büyüyor ve modellerin uyumluluğu önem kazanıyor. Sadece aynı mimariye sahip olmak, aynı temsil uzayına sahip olmak demek değil.

## 4. Önce kendi içinde reasoning — 1 dakika

**Slaytta:** Normal: hidden → token → embedding. Latent: hidden → alignment → embedding.

**Görsel:** İki paralel döngü; token seçiminin atlandığı yeri renklendir.

**Anlatım:** Öncelikle her ara ajanın bir sonrakine iletim yapmadan önce kendi içinde latent reasoning yaptığını bilmekte fayda var. Makale buna Auto-regressive Latent Thoughts Generation diyor.

Normal üretimde son katmandaki hidden state’ten bir token seçiliyor, sonra bu tokenın embedding’i sıradaki adımın girdisi oluyor. Burada ise son katmandaki temsil hizalanıp doğrudan bir sonraki adımın input embedding’i olarak kullanılıyor. Bu döngü belirli sayıda tekrar ediyor.

Latent adım, görünür bir düşünce cümlesi değil; modelin yeni bir temsil üretmesi için yapılan bir hesaplama adımı.

## 5. Çıktıyı neden doğrudan geri vermiyoruz? — 1 dakika 30 saniye

**Slaytta:** Distribution mismatch → alignment. Tek denklem:

$$e=hW_a$$

**Görsel:** Input, ham hidden ve aligned hidden dağılımları. Yakınlaşmanın tam eşitlik olmadığını göster.

**Anlatım:** Reasoning sonrası üretilen hidden state yoğun ve yüksek seviyeli bir temsil. Bunu olduğu gibi girişe verirsek modelin öğrendiği token embedding dağılımından uzak aktivasyonlar oluşabiliyor. Bunun adı out-of-distribution activation.

Ortalamalar, varyanslar ve geometrik yapı farklı olabiliyor. Bir çevirmen gibi davranan linear alignment operator, son katmandan çıkan temsili input uzayına yaklaştırıyor.

Bu matris modelin input embedding ve output projection ağırlıklarından hesaplanıyor. Ana metinde yaklaşık olarak:

$$W_a\approx W_{out}^{\dagger}W_{in}$$

Appendix’te ölçek düzeltmesi ve ridge regularization ekleniyor. Pseudo-inverse kare olmayan veya terslenemeyen matrisler için de bir least-squares çözümü tanımlıyor. Ridge ise küçük singular value yönlerindeki sayısal kararsızlığı azaltıyor.

Matris bir kez hesaplanıp bütün latent adımlarda yeniden kullanılıyor. Ağırlıklara, ölçek tahminine ve regularization seçimine bağlı; evrensel, mutlak bir matris değil. Birkaç prompt verip matrisleri ortalayarak bulunmuyor.

**Teorik dayanak — Theorem A.1:** Makale, varsaydığı dağılım modeli altında Wasserstein mesafesine bir üst sınır veriyor. Alignment bu sınırdaki hatayı azaltmayı hedefliyor; dağılımların birebir eşitliğini garanti etmiyor.

## 6. Ne kadar bilgi taşıyabilir? — 1 dakika 45 saniye

**Slaytta:** Theorem 3.1 ve Remark 3.2. Üç konumlu anahtarlar → latent durum sayısı → text kodları.

$$3^{d_hm}\leq |V|^{m'}\quad\Rightarrow\quad m'\geq\frac{d_hm\log3}{\log|V|}$$

**Anlatım:** Bu teorem bir varsayıma dayanıyor. Her hidden state’in, lineer bağımsız semantik yönlerin birleşimi olduğunu ve her yönün negatif, yok veya pozitif olmak üzere üç durum alabildiğini varsayıyoruz.

Bir latent state için üç üzeri hidden dimension, m adım için üç üzeri hidden dimension çarpı m farklı durum sayıyoruz. Bütün bu dizileri metinle kayıpsız kodlamak istiyorsak, metin tarafında en az o kadar farklı kod olmalı. Sonuç bu sayma argümanından geliyor.

İnsanın zihninde çözüm yolları, ara hesaplar ve şüpheler aynı anda bulunabilir; dışarı yalnızca “tümevarım” diyebilir. Söylediği kelime bütün zihinsel durumu taşımaz. Buradaki soru da bütün olası iç durumları birbirinden ayırabilecek bir metin kodunun ne kadar uzun olması gerektiği.

**Remark 3.2:** Hidden dimension büyüdükçe bu teorik temsil avantajı, vocabulary sabitken lineer artıyor. Makale Qwen3-8B için adım başına yaklaşık 377 katlık bir oran veriyor. Beş latent adım için teorik metin uzunluğu alt sınırı yaklaşık 1886 token.

Bu, modelin içeride 1886 tokenlık faydalı muhakeme yaptığı anlamına gelmiyor. Kapasite, reasoning doğruluğuyla aynı şey değil. Oran da ölçülmüş inference hızlanması değil.

## 7. Şimdi reasoning’i aktaralım — 1 dakika 30 saniye

**Slaytta:** Ajan A → bütün katmanların KV-cache’i → Ajan B.

**Görsel:** İki model bloğu; her katmandan karşılık gelen katmana oklar. Cache içinde “input + latent” etiketleri.

**Anlatım:** Şimdi reasoning yaptık, sırada bunu aktarmak var. Agent A belirli sayıda latent reasoning adımı gerçekleştirdikten sonra bütün transformer katmanlarında birikmiş KV-cache’ler çıkarılıyor. Bu cache başlangıç girdisinin ve üretilen latent düşüncelerin attention için hazırlanmış geçmişini içeriyor.

Agent B latent reasoning’e başlamadan önce bu key ve value matrisleri geçmiş bağlam olarak katman katman önüne ekleniyor. Böylece B’nin yeni query’leri hem aktarılan çalışma belleğine hem kendi bağlamına attention verebiliyor.

**Theorem 3.3 — Information Preservation:** Aynı geçmişi tekrar modelden geçirip K ve V’yi hesaplamakla, o geçmiş için önceden hesaplanmış aynı K ve V’yi kullanmak aynı attention hesabını sağlar.

Bir tabloyu baştan hesaplamak yerine hazır hesaplanmış tabloyu devralmak gibi. Bunun için aynı model hesaplaması, doğru pozisyonlar ve attention mask gibi koşulların korunması gerekiyor. B’nin bağlamının da aktarılan prefix’e uygun biçimde işlenmesi gerekir; bağımsız hesaplanmış iki cache’i rastgele birleştirmek eşdeğerliği garanti etmez.

Buradaki lossless, cache’i yeniden kullanmanın geçmişin hesaplamaya etkisini koruması. Latent düşüncenin doğal dildeki düşünceyle eşitliğine veya farklı modeller arasında otomatik aktarılabilirliğine dair bir kanıt değil.

## 8. Sistemin tamamı ve maliyeti — 45 saniye

**Slaytta:** Planner → Critic → Refiner → Solver. İlk üçü latent, sonuncusu text.

**Anlatım:** Bu akış sonraki ajanlarda da devam ediyor. Sequential yapıda Planner, Critic, Refiner ve Solver var. Hierarchical yapıda ise math, science ve code ajanlarının bilgilerini son bir summarizer birleştiriyor. Bunlar prompt ile verilen roller; her rolün ayrıca eğitilmiş uzman bir model olması gerekmiyor.

**Theorem 3.4 — Complexity:** Makale latent adım sayısına göre hesaplama maliyetini çıkarıp, aynı teorik ifade kapasitesini hedefleyen text sistemiyle karşılaştırıyor. Daha az üretim adımı ve tekrar hesaplamanın önlenmesi maliyet avantajının temel kaynakları. Fiilî hızlanmayı ise deneylerden görmemiz gerekiyor.

## 9. Deneyler ne diyor? — 1 dakika 30 saniye

**Slaytta:** Figure 1 veya seçilmiş bir sonuç tablosu; accuracy, token ve süre için üç gösterge.

**Anlatım:** Sistemi matematik, bilim, sağduyu ve kod üretimini kapsayan dokuz benchmark’ta test etmişler. Qwen3 ailesinden 4B, 8B ve 14B; Llama ailesinden 3B ve 8B modelleri kullanıyorlar.

Karşılaştırma single agent, text MAS ve LatentMAS arasında; MAS için hem sequential hem hierarchical düzen var. Ana deneylerde latent adım bütçeleri 0, 10, 20, 40 ve 80.

Figure 1’in hierarchical sonuç özetinde ortalama +13.3 accuracy artışı, 4.3 kat inference hızlanması ve yüzde 83.7 daha az token raporlanıyor. Bu paneldeki her metriğin baseline’ını şeklin lejandı ve sonuç tablolarıyla birlikte göstermek gerekiyor; üç sayıyı bütün modeller ve bütün baseline’lar karşısında evrensel kazanç gibi sunmuyoruz. Yüzde ile yüzde puanı ayrımını göstermek için slaytta mümkünse ham accuracy değerlerini de bırakıyoruz.

Son ajanın text üretimi hâlâ maliyetli. Latent adım sayısı kadar inference süresi var demek doğru olmaz.

## 10. Mekanizma gerçekten katkı sağlıyor mu? — 1 dakika 30 saniye

**Slaytta:** İki küçük görsel: alignment dağılımı ve latent-step/accuracy eğrisi. Yanına tek ablation tablosu.

**Anlatım:** Üç soruya bakıyorlar. Birincisi, latent temsiller text reasoning ile ilişkili bölgelerde mi? Görselleştirmeler örtüşen bölgeler ve latent tarafta daha geniş dağılım gösteriyor. Ortalama cosine similarity’nin daha düşük olması da daha az yoğunlaşmış temsil lehine bulgu. Fakat bu görseller tek başına aynı anlamı veya doğru muhakemeyi kanıtlamıyor.

İkincisi, alignment etkili mi? Dağılımlar yakınlaşıyor ve makalenin ablation deneylerinde alignment kullanımı görev başarısına katkı sağlıyor. İstatistiksel yakınlık ile semantik başarıyı ayrı değerlendiriyoruz.

Üçüncüsü, daha fazla latent adım her zaman daha iyi mi? Hayır. Makalenin Qwen3-14B analizinde 40–80 adım civarında güçlü performans görülüyor; 10–20 adım da yararlı olabiliyor. Bu aralık modele ve göreve bağlı.

En açıklayıcı kontrol ise Table 7: Qwen3-8B’de latent reasoning veya latent communication tek başına bırakılınca tam LatentMAS’ın gerisinde kalıyor. Örneğin GSM8K: latent reasoning + text communication 85.5, text reasoning + latent communication 90.1, tam LatentMAS 93.8. İki bileşenin birlikte katkısı var.

## 11. İçeriyi nasıl inceleriz, neyle bitiriyoruz? — 45 saniye

**Slaytta:** Training-free · KV uyumluluğu · Yorumlanabilirlik sınırı.

**Anlatım:** Debug mode’da aynı bağlamdan paralel bir text yanıtı üreterek ara ajanların ne yaptığına dair bir probe elde ediyorlar. Bu, latent state’in birebir transkripti değil. GSM8K üzerinde 100 örneklik analizde ara text doğruluğu ile son cevap doğruluğu arasında güçlü ilişki raporluyorlar.

Benim bu makaleden aldığım fikir şu: Modellerin birbirlerine mutlaka bizim okuyabileceğimiz cümlelerle açıklama yapmaları gerekmiyor. Hesapladıkları temsilleri paylaşarak daha az token ve daha az tekrar hesaplamayla işbirliği yapabiliyorlar. Ama bu avantajın koşulları var: uyumlu modeller, doğru cache yönetimi ve sonucu deneyle doğrulamak.

---

## Yedek: Matematik ve ayrıntı soruları

### Alignment’ın tam formülü

$$W_a=\frac1\beta(W_{out}^{T}W_{out}+\lambda I)^{-1}W_{out}^{T}W_{in}$$

- $\beta$: output hidden state ölçeğini karakterize eden katsayı; aktivasyon üzerinden tahmin ediliyor.
- $\lambda$: ridge regularization; küçük özdeğer yönlerinde kararsızlığı azaltıyor.
- $W_a$: aynı ağırlıklar ve ayarlar için bir kez hesaplanıp tekrar kullanılıyor.
- Theorem A.1: $d_W(P_{\hat e,W_a},P_e)\leq\|\beta W_{out}W_a-W_{in}\|_F$. Varsayımlar altında bir üst sınır; exact Wasserstein minimizasyonu veya tam dağılım eşitliği değil.
- Pseudo-inverse’i “1970’te icat edilmiş teknik” diye sunma. Makalenin 1970 referansı ridge regression çalışmasına ait.

### Theorem 3.1’in tam sayma argümanı

$$h=\sum_{i=1}^{d_h}c_i s_i,\quad c_i\in\{-1,0,+1\}$$

Lineer bağımsız $s_i$ sayesinde farklı katsayı dizileri farklı temsiller oluşturuyor. Böylece $|H|=3^{d_h}$ ve $|H^m|=3^{d_hm}$. Kayıpsız kodlama için $|V|^{m'}\geq|H^m|$ gerekir. Logaritma alınca sonuç çıkar. Gerçek modelin bu durumların tamamına eriştiği ayrıca gösterilmiş değil.

Remark 3.2 oranı $d_h\log3/\log|V|$ ifadesinden geliyor. Qwen3-8B’de yaklaşık 377.1. Beş adım için toplamı hesaplayıp en son yukarı yuvarlarız: en az yaklaşık 1886 token. Bu bir vocabulary büyüklüğü değil, kod dizisinin uzunluğudur.

### Theorem 3.3’ün kanıt fikri

$$o=\operatorname{softmax}\left(\frac{qK^T}{\sqrt{d_k}}+M\right)V$$

Aynı query, aynı K/V, aynı mask ve pozisyon işlemleri aynı attention sonucunu verir. Katman çıktıları eşitse sonraki katmandaki query de eşit olur; katmanlar üzerinde tümevarımla son hidden state eşitliğine gidilir. Aynı logits, aynı next-token dağılımını verir; örneklenen tokenların da eşit olması aynı sampling seçimlerini gerektirir. Sayısal uygulamada küçük floating-point farkları olabilir.

### Theorem 3.4 için eleştirel not

Makaledeki latent maliyet $O((d_h^2m+d_hm^2+d_htm)L)$. Appendix B.3, Theorem 3.1’in $\Omega$ alt sınırından sonra $m'=O(d_hm/\log|V|)$ yazarak yerine koyuyor. Alt sınır tek başına bu üst sınırı vermez; sıkı/eşleşen kodlama uzunluğu için ek gerekçe gerekir. Bu yüzden theorem’i koşulsuz çalışma süresi garantisi gibi sunmuyoruz. Ölçülmüş hızlanmalar ayrı deneysel bulgular.

### Tasarım uzayı ayrıntıları

- Embedding ve hidden state tamamen ayrık nesne sınıfları değil; gönderilen temsilin kaynağını ve enjekte edildiği yeri açıkla. Sentetik input embedding bazı yöntemlerde çıktı dağılımından oluşturulabilir; her embedding aktarımı böyle çalışmaz.
- Hidden state aktarımı farklı backbone’lar arasında adapter ile mümkün olabilir. Benzer backbone zorunluluğu evrensel kural değil.
- Prepending, concatenation’ın özel bir yönü; bağımsız iki matematiksel füzyon ailesi gibi sunma.
- Toplama/projection otomatik olarak daha kontrollü veya daha başarılı olmaz. Cross-attention da her durumda en yüksek ifade gücünü garanti etmez.
- Cache restoration’ın en hızlı yöntem olduğu genel olarak söylenemez; maliyet bağlama ve uygulamaya bağlıdır.
- Heterojen ajanlar için trainable adapter makalenin Appendix G’de tartıştığı bir genişletme; mevcut training-free eşdeğerlik kanıtının doğrudan sonucu değil.

## Fact-check sırasında yapılan temel düzeltmeler

| Eski ifade / sorun | Düzenleme |
|---|---|
| 2025 sonunda yayımlandı; en etkili makalelerden | Elimizdeki sürüm ICML 2026. İlk yayın tarihi ve etki sıralaması doğrulanmadan çıkarıldı. |
| Her 8B modelde 4096 boyut, token yaklaşık hece | Qwen3-8B örneğine sınırlandı; tokenın farklı birimler olabileceği belirtildi. |
| Out-of-Order-Distribution | Out-of-distribution olarak düzeltildi. |
| 5–10 prompt ve matris ortalaması | Ağırlıklardan closed-form hesap; aktivasyondan ölçek tahmini olarak düzeltildi. |
| Mutlak/modelden bağımsız alignment | Ağırlıklara, ölçeğe ve ridge parametresine bağlı olduğu belirtildi. |
| Deneyler 1, 5, 10, 20, 40 latent adım | Makalenin ana deneyleri 0, 10, 20, 40, 80. Bizim deneyle karışması önlendi. |
| Dört yöntem, sadece latent hierarchical | Single baseline ve iki MAS düzeninde text/latent karşılaştırmaları olarak düzeltildi. |
| Embedding örtüşmesi semantik eşitliği kanıtlar | Temsil ilişkisi ve çeşitliliğe dair destekleyici bulgu olarak sınırlandı. |
| Alignment ortalama %3 başarı artırıyor | Baseline ve yüzde puanı ayrımı belirtilmeden tek sayı kullanılmadı. |
| Temperature 0.6, top-p 0.95 testler sonucunda seçildi | Bu seçim gerekçesi doğrulanmadığı için ana anlatımdan çıkarıldı. |
| Lossless her türlü bilginin eksiksiz aktarımı | Aynı hesaplamanın KV-cache üzerinden korunması koşulları açıklandı. |

## Kaynak yerleri

- Giriş ve genel sonuçlar: s. 1, Figure 1; deney tabloları s. 6–7.
- MAS rolleri ve latent döngü: s. 3–5, Figures 2–3.
- Alignment: Appendix A, s. 15–17; ek analiz Appendix E.1, s. 25.
- Theorem 3.1, Remark 3.2: s. 4; Assumption B.1 ve kanıt s. 18.
- Theorem 3.3: s. 5; kanıt s. 18–19.
- Theorem 3.4: s. 5; kanıt s. 19.
- Benchmark ve değerlendirme: Appendix C, s. 20–21.
- Temsil çeşitliliği ve hybrid ablation: Appendix E.2–E.3, s. 25–26.
- Debug: Appendix F, s. 26; heterojen ajanlar Appendix G, s. 27.

Kaynak PDF: C:/Users/PC_4218_GD26/Desktop/eren-agentic-ai/Papers/Latent Collaboration in Multi-Agent Systems.pdf

Orijinal notlar Downloads klasöründe korunmuştur. Görsellerdeki teorem içerikleri düzenlenmiş metinde LaTeX olarak yeniden yazılmıştır; çıktı dışarıdaki resim dosyalarına bağımlı değildir.
