# SEC 401.2 Sunum Videosu Konuşma Metni (5–10 Dakika)

**Proje:** Multi-Hop Target-Stance Reasoning in Reply Chains: A Controlled Turkish–English LLM Evaluation  
**Ders:** SEC 401.2 Artificial Intelligence — ALKU Bilgisayar Mühendisliği Bölümü (Option 4)  
**Konuşmacılar:** Enes Baylav (Üye 1) & Ertuğrul Kızıl (Üye 2)  
**Hedef Süre:** ~8 dakika 15 saniye (Enes ~4 dk 05 sn | Ertuğrul ~4 dk 10 sn — her iki üye kamera açık)

---

## Çekim & Ekran Paylaşımı Planı

| Zaman Aralığı | Süre | Konuşmacı | Ekranda Gösterilecek Materyal | Kapsanan Rubrik Maddesi |
|---|---:|---|---|---|
| `0:00 – 0:45` | 0:45 | **Enes** *(her iki üye kamerada)* | `README.md` başlık bloğu | Takım tanıtımı, proje başlığı & kapsam |
| `0:45 – 2:00` | 1:15 | **Enes** | `README.md` §1 & §3.1 (işaret çarpımı formülü) | Araştırma soruları (`SQ1`, `SQ2`) & neden sentetik reply-chain |
| `2:00 – 3:40` | 1:40 | **Enes** | Canlı kod & veri: `src/solver.py`, `data/test_60.json`, `src/scorer.py` | Deterministik çözücü, 60-vaka dengesi, pilot → lock, katı regex scorer |
| `3:40 – 5:35` | 1:55 | **Ertuğrul** | `results/figures/fig1`, `fig2`, `fig4` | 4 model (2 aile) + 8-bit/greedy kurulum, ana `direct` sonuçları (720 üretim) & flip analizi |
| `5:35 – 6:35` | 1:00 | **Ertuğrul** | `results/scored/error_analysis_candidates.md` (`final_003`, `final_001`, `final_007`) | Ham çıktılarla somut hata incelemesi (double-negation & `ANSAYIN: FAVOR`) |
| `6:35 – 7:45` | 1:10 | **Ertuğrul** | `results/figures/fig5_direct_vs_cot.png` & `fig6_ci_and_significance.png` | Opsiyonel `cot` çalışması (Cosmos-9B %98.3 EN / %78.3 TR, −20 pp dil açığı, Trendyol-7B çöküşü) |
| `7:45 – 8:15` | 0:30 | **Enes + Ertuğrul** *(ikisi birlikte)* | `README.md` §7–§9 & terminalde `pytest -v` | Sonuç, kısıtlar, yeniden üretilebilirlik & AI kullanım beyanı |

### Çekim Öncesi Hızlı Kontrol Listesi
- [ ] Her iki konuşmacının kamerası video boyunca (veya en azından kendi bölümlerinde + açılış/kapanışta) görünür olsun (Picture-in-Picture / yan yana).
- [ ] Ekran paylaşımında açılacak sekmeler hazır olsun: `README.md`, `src/solver.py`, `data/test_60.json`, `src/scorer.py`, `fig1` / `fig2` / `fig4` / `fig5`, `error_analysis_candidates.md`.
- [ ] Yazı tipi okunaklı (en az %125 zoom) olsun.
- [ ] Video dosyası (`.mp4` vb.) **GitHub'a yüklenmeyecek**; YouTube (Unlisted) veya Google Drive bağlantısı `README.md` içindeki `VIDEO_LINK_HERE` alanına eklenecek.

---

## Bölüm 1 — Açılış, Araştırma Sorusu ve Neden İmzalı Yanıt Zincirleri? (Enes Baylav | `0:00 – 2:00`)

> **[Kamera: Enes ve Ertuğrul yan yana görünür. Ekran: `README.md` üst başlığı.]**

**Enes (`0:00 – 0:45`):**  
Merhaba hocam, merhaba arkadaşlar. Ben Enes Baylav, takım arkadaşım Ertuğrul Kızıl ile birlikte SEC 401.2 Artificial Intelligence dersi kapsamında Option 4 olarak tasarladığımız araştırma projemizi sunuyoruz. Projemizin başlığı: *Multi-Hop Target-Stance Reasoning in Reply Chains: A Controlled Turkish–English LLM Evaluation*.

Kısaca neyi ölçtük? Büyük dil modellerinin bir tartışma zincirinde, kimin kime yanıt verdiğini ve katılma/katılmama ilişkilerini birden fazla adım boyunca takip ederek hedef kullanıcının nihai tutumunu bulup bulamadığını kontrollü bir deneyle test ettik.

> **[Ekran: `README.md` §1 Araştırma Soruları ve §3.1 işaret çarpımı denklemi.]**

**Enes (`0:45 – 2:00`):**  
Ana araştırma sorumuz şu: *İstem dili — yani İngilizce yerine Türkçe kullanmak — ve ana zincire ait olmayan ilgisiz yan dal yanıtları (distractor'lar), 3 ila 5 adımlı target-stance muhakemesinde LLM doğruluğunu nasıl etkiler?*

Bunu iki alt soruya böldük:
- **SQ1 (Dil Etkisi):** Birebir aynı yanıt grafiği üzerinde `EN-Ordered` ve `TR-Ordered` koşulları arasında doğruluk nasıl değişiyor?
- **SQ2 (Distractor Etkisi):** Türkçede aynı zincire 2 tane ilgisiz yan dal yanıtı eklendiğinde (`TR-Ordered` → `TR-Distractor`) doğruluk nasıl etkileniyor ve hangi tekil vakalar doğru iken yanlışa dönüyor?

Peki neden gerçek Twitter/X verisi yerine **sentetik signed reply-chain** kullandık? Gerçek tartışmalarda modellerin siyasi önyargıları, dünya bilgisi veya ironi gibi değişkenler muhakeme yeteneğini gölgeliyor. Biz ise *Kuzey Park bisiklet yolu* veya *Kuzey Yurdu çamaşırhane yenilemesi* gibi 20 tamamen nötr, kurgusal yerel/kampüs konusu ve her ilişki tipi için birebir eşleştirilmiş 5'er Türkçe–İngilizce şablon kullandık.

Matematiksel tanımımız çok net: kök gönderi konuya karşı $+1$ (destek) veya $-1$ (karşı) bir tutum belirtiyor. Zincirdeki her sonraki yanıt bir önceki kullanıcıya $+1$ (aynı fikirde) veya $-1$ (farklı fikirde) ilişkisiyle bağlanıyor. Dolayısıyla hedef kullanıcı $u_n$'in gerçek tutumu deterministik olarak:
$$s_n = s_1 \prod_{k=2}^{n} r_k = s_1 (-1)^d$$
şeklinde hesaplanıyor; burada $d$, ana zincirdeki karşıtlık (negation) kenar sayısı.

---

## Bölüm 2 — `src/solver.py`, `data/test_60.json` ve Kilitli Protokol (Enes Baylav | `2:00 – 3:40`)

> **[Ekran: VS Code'da `src/solver.py` dosyasını aç, özellikle `solve_case` fonksiyonunu (`satır 49–123`) vurgula.]**

**Enes (`2:00 – 2:45`):**  
Doğru cevabın tek kaynağı `src/solver.py` içindeki deterministik çözücümüz. Gördüğünüz gibi `solve_case` fonksiyonu önce graf bütünlüğünü doğruluyor: kök düğümün hedefi mutlaka `"TOPIC"` olmalı, her adım tam bir önceki kullanıcıya yanıt vermeli, `query_user` zincirin son düğümü olmalı ve ana zincir ile distractor kullanıcı adları arasında hiçbir çakışma bulunmamalı. Ardından yalnızca `validated_chain` üzerindeki `rel` değerlerini çarparak `ground_truth_tr` (`DESTEK`/`KARŞI`) ve `ground_truth_en` (`FAVOR`/`AGAINST`) etiketlerini üretiyor; yan dallar çarpıma kesinlikle girmiyor.

> **[Ekran: `data/test_60.json` dosyasını aç (`seed: 2026`, `count: 60`, `final_003` vakasını göster: `en_ordered`, `tr_ordered`, `tr_distractor`).]**

**Enes (`2:45 – 3:40`):**  
Şimdi kilitli test setimiz `data/test_60.json`'a bakalım. `seed=2026` ile deterministik olarak üretilen 60 temel vakamız var: 3, 4 ve 5 hop derinliğinin her birinde tam 20 vaka bulunuyor ve her hop grubunun içinde tam 10 `FAVOR`/`DESTEK` ile 10 `AGAINST`/`KARŞI` var. Yani hem genel olarak hem de her hop derinliğinde sınıf dengesi birebir %50/%50; çoğunluk tabanı (**majority baseline**) tam **%50.0**.

Burada `final_003` örneğine bakarsanız: `en_ordered` ve `tr_ordered` aynı 3-hop zincirinin birebir çevirisi (`Mert → Selin → Zeynep → Burak`, doğru cevap `DESTEK`). `tr_distractor` koşulunda ise 2 yan dal gönderisi ekleniyor: `Can` orta kısımda `Selin`'e yanıt veriyor, `Furkan` ise en son satırda `Can`'a yanıt veriyor. Üstelik üretecimiz yan dal yaprağının (`Furkan`) tutumunu her vakada gerçek cevabın tam zıttı olacak şekilde kuruyor; böylece "son satıra bakıp tahmin et" gibi kestirmeler başarısız oluyor.

Test setini kilitlemeden önce 8 vakalık ayrı bir pilot (`data/pilot_8.json`) çalıştırdık. İlk pilotta 4-bit NF4 kuantizasyon yazım bozulmalarına yol açtığı için tüm modellerde **uniform 8-bit** yüklemeye geçtik ve İngilizce ile Türkçe arasındaki serbest CoT asimetrisini gidermek için ana deneyde tek satırlık katı `direct` istemini dondurduk. Değerlendirmede `src/scorer.py`, Türkçe noktasız `ı/I` kuralına duyarlı ve kelime sınırlı regex kullanıyor (`CEVAP: DESTEK|KARŞI`, `ANSWER: FAVOR|AGAINST`). Ham çıktılara kesinlikle elle müdahale etmiyoruz; geçersiz veya kesilmiş tüm çıktılar paydada kalıyor ve 0 puan alıyor.

Şimdi değerlendirme kurulumu ve sonuçlar için sözü Ertuğrul'a bırakıyorum.

---

## Bölüm 3 — Modeller, Ana `direct` Sonuçları ve Somut Hata İncelemesi (Ertuğrul Kızıl | `3:40 – 6:35`)

> **[Kamera: Ertuğrul ön planda (Enes küçük pencerede kalabilir). Ekran: `results/figures/fig1_accuracy_by_model_condition.png`.]**

**Ertuğrul (`3:40 – 4:40`):**  
Teşekkürler Enes. Ben Ertuğrul Kızıl. Kilitli 60 vakayı üç koşulda, yani model başına 180, toplamda 720 `direct` ve 720 `cot` olmak üzere **1.440 üretimle** iki farklı mimari aileden **dört açık kaynak model** üzerinde Google Colab GPU'da koşturduk:
1. `Qwen/Qwen2.5-7B-Instruct` — genel çok dilli 7B baz model,
2. `Trendyol/Trendyol-LLM-7B-chat-v4.1.0` — Qwen2.5-7B tabanlı Türkçe uyarlanmış 7B model,
3. `Qwen/Qwen3-4B-Instruct-2507` — daha yeni ve kompakt 4B çok dilli model,
4. `ytu-ce-cosmos/Turkish-Gemma-9b-v0.1` (`Cosmos-Gemma-9B`) — Gemma-2 mimarisi tabanlı Türkçe uyarlanmış 9B model; böylece bulgularımızın yalnızca Qwen ailesine özgü olmadığını doğruladık.

Hepsini aynı 8-bit `bitsandbytes` kuantizasyonu, deterministik greedy decoding (`do_sample=False`) ve `direct` modda `max_new_tokens=64` bütçesiyle çalıştırdık.

Ekrandaki **Şekil 1** ana `direct` sonuçlarını özetliyor ve ilk bulgumuz çok net: **tek geçişte parite takibi her iki mimari ailede de başarısız oluyor** (genel doğruluk 285/720, yani %39.6).
- Qwen ailesindeki 9 hücrenin tamamı %50.0 majority baseline'ın altında: `qwen25_7b` %48.3 / %46.7 / %48.3, `trendyol_7b` %31.7 → %45.0 → %36.7, `qwen3_4b` ise %40.0 → %11.7 / %13.3.
- Cross-family 9B `cosmos_gemma_9b` bile `0` format hatasıyla yalnızca **%51.7 (`EN-Ordered`), %53.3 (`TR-Ordered`) ve %48.3 (`TR-Distractor`)** alarak şans sınırında kalıyor; özellikle tek olumsuzlama ($d=1$) vakalarında %81.3 iken ikinci olumsuzlama ($d=2$) gelince %35.3–%41.2'ye çakılıyor.

> **[Ekran: `results/figures/fig2_label_distribution_and_invalid.png` ve ardından `results/figures/fig4_condition_flips.png`.]**

**Ertuğrul (`4:40 – 5:35`):**  
Neden böyle olduğunu **Şekil 2** çok net açıklıyor:
- `qwen25_7b` hiç format hatası yapmasa da (`0 invalid`), Türkçede ciddi bir **negatif sınıf çöküşü** yaşıyor: `TR-Ordered`'da 60 vakanın **56'sında (%93)** `KARŞI` tahmin ediyor!
- `qwen3_4b` ise Türkçede "açıklama yazma" kuralını dinlemeyip adım adım açıklama yazmaya başlıyor ve 64 token sınırında kesildiği için vakaların %77–%80'inde (`46/60` ve `48/60`) `INVALID` kalıyor.
- **Şekil 4**'teki eşleştirilmiş geçişlere (condition flips) baktığımızda, distractor eklendiğinde Türkçe uyarlanmış her iki model de düşüyor: `trendyol_7b` **−8.3 puan** (`6 C→I`, net −5), `cosmos_gemma_9b` ise **−5.0 puan** (`10 C→I`, net −3) geriliyor.

> **[Ekran: `results/scored/error_analysis_candidates.md` dosyasını aç; önce `qwen3_4b | TR-Distractor | final_003`, sonra `trendyol_7b | EN-Ordered | final_001` ve `TR-Distractor | final_007` ham çıktılarını göster.]**

**Ertuğrul (`5:35 – 6:35`):**  
720 `direct` çıktısındaki 435 yanlışı 6 karşılıklı dışlayıcı kategoride inceledik (`95` kesilme, `52` diğer format ihlali, `218` yüksek negation valid yanlış, `70` düşük negation valid yanlış). İki somut, düzenlenmemiş ham örneği paylaşmak istiyorum:

İlki `qwen3_4b`, `TR-Distractor`, `final_003` (gerçek cevap `DESTEK`, 3 hop, 2 negation):
Model 64 token sınırına çarpıp `CEVAP:` yazamadan kesiliyor — ama asıl kritik hata satır içinde gizli. Şöyle yazmış: *"Selin: Karşı ... Can: Karşı (Selin ile aynı görüşü paylaşmıyorum → Selin'in Karşı olduğu için Can da Karşı)"*. Yani hem yan daldaki `Can`'ı takip etmiş hem de açık bir **double-negation (çift olumsuzlama) hatası** yapmış: Karşı olan biriyle aynı görüşü paylaşmamak `Destek` olması gerekirken `Karşı` demiş.

İkinci örnek `trendyol_7b`: İngilizce `EN-Ordered` koşulunda 20 geçersiz çıktının tamamı kod-karışımlı bozuk ön eklerden geliyor — örneğin `final_001`'de `ANSWER: FAVOR` yerine doğrudan `ANSAYIN: FAVOR` üretmiş! Türkçede ise `final_007`'de `TR-Ordered` koşulunda `CEVAP: DESTEK` ile doğru bilirken, distractor eklenince `CEVAP:` etiketini tamamen bırakıp tartışmadaki cümleyi aynen tekrar etmiş.

---

## Bölüm 4 — Opsiyonel `cot` Araştırması ve Kapanış (Ertuğrul Kızıl & Enes Baylav | `6:35 – 8:15`)

> **[Ekran: `results/figures/fig5_direct_vs_cot.png` ve `results/figures/fig6_ci_and_significance.png`.]**

**Ertuğrul (`6:35 – 7:45`):**  
Ana deneyde hiçbir model tek geçişte şans sınırını aşamayınca, aynı kilitli 60 vaka ve aynı katı scorer üzerinde **yapılandırılmış ara temsil (`cot`)** istemini test ettik (`Kullanıcı -> Hedef -> (+1/-1) -> Tutum`, `max_new_tokens=512`). **Şekil 5 ve Şekil 6** (95% Wilson güven aralıkları ve Exact McNemar testleri) çarpıcı dört farklı davranışı ortaya koyuyor:

1. **Çözülebilirlik kanıtı ve saf diller arası muhakeme açığı (`Cosmos-Gemma-9B`):** `cosmos_gemma_9b` İngilizce CoT'ta %51.7'den **%98.3'e (59/60, +46.7 puan, $p < 0.000001$, `0 invalid`)** fırlayarak kıyaslama görevimizin tamamen çözülebilir olduğunu kanıtlıyor! Türkçede de **%78.3 (`TR-Ordered`, +25.0 puan, $p = 0.000729$)** ve **%73.3 (`TR-Distractor`, +25.0 puan, $p = 0.005925$)** seviyesine çıkıyor. Ancak her iki dilde de sıfır format hatası (`0 invalid`) yapmasına rağmen İngilizceden Türkçeye **−20.0 puanlık ($p = 0.001831$)** istatistiksel olarak anlamlı bir düşüş yaşıyor — yani Türkçe uyarlanmış bir 9B modelde bile saf, formattan bağımsız bir diller arası muhakeme açığı mevcut.
2. **Küçük modelde büyük kazanım (`Qwen3-4B`):** `qwen3_4b` Türkçede kesilme sorununu sıfırlayarak %11.7'den **%60.0'a (+48.3 puan, $p < 0.000001$)** ve %13.3'ten **%55.0'e (+41.7 puan)** sıçrıyor. İngilizce CoT'ta ise 30 vakada `ANSWER: FAVER` yazım hatası yaptığı için katı skoru %40.0'da kalıyor (ikincil format tanısı %83.3).
3. **İki Türkçe uyarlanmış model arasında keskin zıtlık (`Cosmos-9B` vs. `Trendyol-7B`):** `cosmos_gemma_9b` Türkçe CoT'ta %78.3 / %73.3'e çıkarken, `trendyol_7b` zorunlu `CEVAP:` ön ekini atladığı için **%0.0 (−45.0 puan, 58/60 invalid)** ve **%1.7 (−35.0 puan, 57/60 invalid)** seviyesine çöküyor.

> **[Kamera: Enes ve Ertuğrul tekrar birlikte görünür. Ekran: `README.md` §7–§9 (Sonuç, Kısıtlar, Reproducibility) ve kısa `pytest -v` çıktısı.]**

**Ertuğrul (`7:45 – 8:00`):**  
Özetle; 4B–9B ölçeğindeki modeller iki farklı mimari ailede de tek geçişte işaret paritesi takibini çözemiyor. Yapılandırılmış ara temsil `Cosmos-Gemma-9B`'yi İngilizcede %98.3'e taşırken Türkçede %78.3'te bırakarak saf bir diller arası muhakeme açığını belgeliyor ve Türkçe uyarlama stratejilerinin yönerge takibinde ne kadar farklılaşabildiğini (`Cosmos-9B` vs. `Trendyol-7B`) gösteriyor. Kısıtlarımız arasında şablonların sentetik olması, 60 vakalık örneklem boyutu, 8-bit kuantizasyon ve 2 model ailesi / 4 model kapsamı yer alıyor.

**Enes (`8:00 – 8:15`):**  
1.440 ham JSONL çıktısının tamamı düzenlenmeden depomuzda saklanıyor; `pytest -v` test paketimiz, `src/analyze_results.py` betiğimiz ve GitHub Pages üzerindeki etkileşimli vaka gezginimizle (`docs/index.html`) tüm tablolar, 6 grafik ve ham örnekler tek komutla yeniden üretilebiliyor. Ayrıca `README.md` sonunda belirttiğimiz gibi, planlama, iskelet kod/test yazımı ve rapor düzenlemesinde Gemini ve Antigravity araçlarından destek aldık; ancak deney tasarımı, şablon kontrolü, tüm Colab GPU koşuları ve sonuç doğrulaması tamamen ikimizin sorumluluğundadır. Dinlediğiniz için teşekkür ederiz!
