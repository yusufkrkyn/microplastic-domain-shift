# Çalışma Planı — İP1, İP2, İP3, İP4

**Dayanak:** TÜBİTAK 2209-A araştırma önerisi, son sürüm (vSON). İP1–İP3 = rapordaki 1–6. aylar, burada 2 aya sıkıştırıldı.
**Dönem:** 9 Aralık 2026 – 28 Şubat 2027 (İP4 eklendi)
**Tempo:** hafta içi günde ~1 saat, hafta sonu günde ~2 saat (haftada ~9 saat, toplam ~75 saat)
**Kural:** Her oturum bir **çıktı** ile biter (dosya, tablo, not ya da commit). Bitince kutucuğu `[x]` yap ve commit at:
`git commit -am "Plan: <gün> tamam"`. GitHub profilindeki yeşil kareler buradan gelir.

Simgeler: 🧑 sen yaparsın · 🤝 Claude ile birlikte · ⏳ arka planda çalışır (GPU), sen başka iş yaparsın

---

> **11 Aralık notu:** Plan öne çekildi: veri hazırlama ve PyQt6 ilk sürümü bitti, 12 eğitim ve iki yönlü testler ön deney olarak tamamlandı (`docs/sonuclar.md`); danışman onayından sonra kesinleşir. Planda adı geçen `hf3`, `ext3`, `prepare_hf.py`, `prepare_ext.py` yerine `hf`, `jh`, `prepare_data.py` kullanılıyor. Güncel veri bulguları: `docs/veri_dogrulama.md`.

## Durum özeti (8 Aralık 2026, başlangıç günü)

- [x] Rapor okundu, proje klasörü ve git deposu kuruldu
- [x] Python 3.11, GitHub CLI, PyTorch (CUDA) ve Ultralytics kurulumu
- [x] HF veri kümesi (`amateurmind/microplastic-detection`) indirildi: 1725/322/55 görüntü, MIT lisansı, sayılar veri kartıyla birebir
vSON raporu iki kaynağı "aday" olarak bırakıp iki soruyu doğrulanmak üzere açık tutuyordu. İkisi de cevaplandı:

- [x] **Soru 1 (HF: 6 sınıflı `data.yaml` mı, iki aşamalı tek sınıf mı?)** Arşiv açıldı, etiketler sayıldı. İkisi de doğru: veri **birleştirilmiş**. 1.646 görüntü yalnızca genel `microplastic` sınıfında (Aşama 1 tespit verisi). Fiber/Film/Fragment ise **401 görüntüde doğrudan YOLO tespit etiketi** olarak var (320 train + 81 valid, tek Roboflow kaynağı `kueranan_*`, 640×640, ~1.150 Fiber / ~1.205 Film / ~1.190 Fragment örneği). `foam` sınıfının hiç örneği yok. Hazır test bölümü yalnızca genel sınıfı içeriyor, bu yüzden 3 sınıf için kullanılamaz. Etiketler karışık: çoğu kutu, bir kısmı poligon. Train/valid arasında ortak temel görüntü yok (sızıntı yok). → **Eğitim kaynağı olarak kullanılabilir, ama küçük.**
- [x] **Soru 2 (Sagarmatha tam paketi indirilebilir mi?)** Hayır. Makalenin gösterdiği GitHub deposunda yalnızca kod, 6 adet `.pt` ağırlığı ve tek örnek görüntü var. Etiket dosyası ve lisans yok; ek materyal tek bir PDF. → vSON'daki B planı devreye girdi: **danışman onayıyla** alternatif kaynak.
- [x] **Bulgu 3 (Pellet):** 401 morfoloji görüntüsünün neredeyse tamamında Pallet nesnesi de var. "Pallet içeren görüntüyü dışla" kuralıyla yalnızca 16 görüntü kalıyor. → Pellet'in **nasıl** dışarıda bırakılacağına karar verilmeli (Hafta 0, Cumartesi):
  - **Seçenek A (önerilen):** HF'de 4 sınıfla eğit (fiber, film, fragment, pallet); **değerlendirmede yalnızca 3 ortak sınıf** raporlanır, pallet tahminleri metrikten çıkarılır. Görüntü kaybı yok, pellet'ler "arka plan" diye öğretilmez.
  - **Seçenek B:** Pallet kutularını sil, görüntüyü 3 sınıfla tut. Basit, ama pellet'ler etiketsiz kalır ve model onları arka plan olarak öğrenir.
- [x] Kararlar: (a) yazarlardan tam veri istenecek, (b) beklerken alternatif dış kaynak aranacak ve danışmana sunulacak, (c) iç test HF train'inden temel görüntü bazlı %15 ayrılacak (hazır test bölümü 3 sınıf içermediği için)
- [x] Taslak kod: `prepare_hf.py` (Codex), `validate_dataset.py` (agy), `train.py`, `evaluate.py`, `summarize.py` (Claude). Henüz test edilmedi.

---

## AŞAMA 1 — İP1: Literatür taraması ve iki veri kümesinin doğrulanması (9 Ara – 3 Oca)

### Hafta 0 · 9–13 Aralık: kurulum ve ilk veri
| Gün | Süre | Görev | Çıktı |
|---|---|---|---|
| [x] Çar 9 | 1 sa | 🧑 `gh auth login` ile GitHub'a giriş; 🤝 depoyu public olarak GitHub'a gönderme | GitHub'da depo |
| [x] Per 10 | 1 sa | 🧑 YOLO temelleri: bounding box, IoU, precision/recall, mAP@0.5 ve mAP@0.5:0.95 farkı | `docs/notlar/01_yolo_temelleri.md` |
| [ ] Cum 11 | 1 sa | 🤝 Danışmana durum e-postası: iki doğrulama sorusunun cevabı, B planı için **onay isteği** + 🧑 Baniya vd. yazarlarına tam veri talebi + Zenodo EcoLens (23077899) erişim talebi (taslakları Claude hazırlar, **sen gönderirsin**). Adaylar: `docs/dis_veri_adaylari.md` | gönderilmiş 3 talep |
| [x] Cmt 12 | 2 sa | 🤝 **Pellet kararı (A/B)**, `prepare_hf.py`'yi karara göre güncelleme, testler, `hf3` veri kümesini oluşturma | `data/processed/hf3`, `stats.json` |
| [x] Paz 13 | 2 sa | 🤝 `validate_dataset.py` ile HF doğrulama (geçersiz satır, yineleme, sızıntı), 20 örnek görüntüyü kutularıyla inceleme | `docs/veri_dogrulama_hf.md` |

### Hafta 1 · 14–20 Aralık: literatür taraması
Her makale için tek tablo satırı: amaç, veri (kaynak, sınıflar, görüntü sayısı, lisans), yöntem, metrik, **verisi indirilebilir mi?**, bizim projeye katkısı.
| Gün | Süre | Görev | Çıktı |
|---|---|---|---|
| [ ] Pzt 14 | 1 sa | 🧑 [1] Hartmann 2019 (tanım/sınıflandırma) + [2] Shim 2017 (tanımlama yöntemleri) | `docs/literatur.md` 2 satır |
| [ ] Sal 15 | 1 sa | 🧑 [4] Shi vd. 2022 (SEM + derin öğrenme) | +1 satır |
| [ ] Çar 16 | 1 sa | 🧑 [5] Lee vd. 2024 (kanalizasyon veri kümesi; Fiber/Fragment var, Film yok) | +1 satır |
| [ ] Per 17 | 1 sa | 🧑 [9] Yao vd. 2025 (5 morfoloji sınıfı; veri yalnızca istek üzerine) | +1 satır |
| [ ] Cum 18 | 1 sa | 🧑 [3] Sami vd. 2026 + [8] Baniya vd. 2026 (dış test makalesi; filtre bazlı bölme) | +2 satır |
| [ ] Cmt 19 | 2 sa | 🧑 [6] Imbulgoda 2026 (alan kayması / domain generalization) + 🤝 literatürdeki boşluğun yazılması | `docs/literatur.md` "Boşluk" bölümü |
| [ ] Paz 20 | 2 sa | 🤝 Alternatif dış kaynak adaylarının karşılaştırılması. Ölçütler (vSON): tam indirilebilir görüntü + etiket, Fiber/Film/Fragment, kullanılabilir lisans, HF'den bağımsız (farklı laboratuvar, yineleme yok), **iki yönlü eğitim için yeterli büyüklük**. Önerilen aday **danışman onayına** sunulur | `docs/dis_veri_secimi.md` 🔒 **onay kapısı** |

### Hafta 2 · 21–27 Aralık: dış veri kümesi ve ortak şema
| Gün | Süre | Görev | Çıktı |
|---|---|---|---|
| [ ] Pzt 21 | 1 sa | 🧑 Seçilen dış verinin indirilmesi; lisans, köken, atıf bilgisinin kaydı | `data/raw/<dis_veri>/`, kaynakça |
| [x] Sal 22 | 1 sa | 🤝 Sınıf eşleştirme tablosu: iki kaynakta Fiber/Film/Fragment tanımları, dışlanan sınıflar | `docs/sinif_eslestirme.md` |
| [x] Çar 23 | 1 sa | 🤝 `prepare_ext.py`: dış veriyi ortak YOLO şemasına çevirme (0 fiber, 1 film, 2 fragment) | `data/processed/ext3` |
| [x] Per 24 | 1 sa | 🤝 Çapraz yineleme kontrolü: HF ile dış veri arasında phash ile **sızıntı yok** kanıtı | `results/sizinti_kontrolu.json` |
| [ ] Cum 25 | 1 sa | 🧑 Dış veriden 20 örneği kutularıyla inceleme; şüpheli etiketleri not alma | `docs/veri_dogrulama_ext.md` |
| [x] Cmt 26 | 2 sa | 🤝 İki veri kümesinin karşılaştırma tablosu + grafikler (sınıf dağılımı, görüntü boyutu, nesne boyutu) | `results/figures/veri_karsilastirma.png` |
| [ ] Paz 27 | 2 sa | 🧑 İP1 kapanış notu (1 sayfa) + danışmana gönderim | `docs/IP1_rapor.md` ✅ **İP1 biter** |

### Hafta 3 · 28 Aralık – 3 Ocak: tampon ve yılbaşı
| Gün | Süre | Görev | Çıktı |
|---|---|---|---|
| [ ] Pzt 28 | 1 sa | 🧑 İP1'de kalan işler / danışman geri bildirimi | — |
| [x] Sal 29 | 1 sa | 🤝 Deneme eğitimi: 1 epok, boru hattı uçtan uca çalışıyor mu | ilk `runs/train/...` |
| [x] Çar 30 | 1 sa | 🧑 Eğitim çıktılarını okumayı öğrenme (`results.csv`, kayıp eğrileri) | `docs/notlar/02_egitim_ciktilari.md` |
| — 31 Ara, 1 Oca | — | Tatil | — |
| [x] Cmt 2 | 2 sa | Tampon (geride kalan gün varsa) | — |
| [x] Paz 3 | 2 sa | Tampon / yazarlardan cevap geldiyse Sagarmatha verisini İP1 adımlarından geçirme | — |

---

## AŞAMA 2 — İP2: Modelin eğitilmesi ve veri kümesi içi doğrulama (4 – 24 Ocak)

Protokol (rapordan): YOLOv8n, önceden eğitilmiş ağırlıklar, 640×640, en fazla 50 epok, erken durdurma, **model seçimi yalnızca kaynağın doğrulama bölümüyle**, artırmalı ve artırmasız, her biri 3 tekrar (seed 0, 1, 2), karma hassasiyet (AMP) açık. Bir eğitim RTX 3050'de (4 GB) tahminen 5–15 dakika sürer.

### Hafta 4 · 4–10 Ocak
| Gün | Süre | Görev | Çıktı |
|---|---|---|---|
| [x] Pzt 4 | 1 sa | 🤝 Deney protokolünün yazılması (sabit ayarlar, artırma listesi, neden mosaic kapalı) | `docs/deney_protokolu.md` |
| [x] Sal 5 | 1 sa | 🧑 Transfer öğrenme ve erken durdurma nedir, kısa not | `docs/notlar/03_transfer_ogrenme.md` |
| [x] Çar 6 | 1 sa | 🤝 GPU bellek testi (batch 8/16), süre ölçümü | protokolde batch kararı |
| [x] Per 7 | 1 sa | 🤝 `train.py` / `evaluate.py` gözden geçirme ve küçük testler | commit |
| [x] Cum 8 | 1 sa | 🧑 Hiperparametre kuralı: dış test **hiç** kullanılmayacak; kontrol listesi | protokole ek |
| [x] Cmt 9 | 2 sa | ⏳ **Artırmalı** eğitim × 3 seed; beklerken eğri okuma | `runs/train/hf3_aug_s{0,1,2}` |
| [x] Paz 10 | 2 sa | ⏳ **Artırmasız** eğitim × 3 seed | `runs/train/hf3_noaug_s{0,1,2}` |

### Hafta 5 · 11–17 Ocak: iç doğrulama
| Gün | Süre | Görev | Çıktı |
|---|---|---|---|
| [x] Pzt 11 | 1 sa | 🤝 6 modelin doğrulama (val) değerlendirmesi | `results/eval/*__hf3-val.json` |
| [x] Sal 12 | 1 sa | 🤝 6 modelin iç test değerlendirmesi | `results/eval/*__hf3-test.json` |
| [x] Çar 13 | 1 sa | 🧑 Sınıf bazlı tablo (P, R, F1, mAP@0.5, mAP@0.5:0.95; ortalama ± std) | `results/ic_dogrulama.md` |
| [x] Per 14 | 1 sa | 🧑 Karmaşıklık matrisi yorumu: hangi sınıflar karışıyor? | tabloya yorum |
| [x] Cum 15 | 1 sa | 🧑 Eğitim süresi, çıkarım süresi, model boyutu tablosu | tabloya ek |
| [x] Cmt 16 | 2 sa | 🤝 İç doğrulama hatalı örnekleri (yanlış pozitif / kaçırılan) görselleştirme | `results/figures/ic_hatalar/` |
| [ ] Paz 17 | 2 sa | 🧑 İP2 kapanış notu + danışmana gönderim; **ayarlar dondurulur** | `docs/IP2_rapor.md` ✅ **İP2 biter** |

### Hafta 6 · 18–24 Ocak: ikinci yön (dış kaynakta eğitim)
vSON Hedef 2 ve Hipotez 1–3 **iki yönlü** deney istiyor: model ikinci kaynakta da eğitilip HF iç testinde değerlendirilecek.
| Gün | Süre | Görev | Çıktı |
|---|---|---|---|
| [x] Pzt 18 – Cum 22 | 1 sa/gün | 🤝 Ters yön hazırlığı: dış veride eğitim/val bölümü, aynı protokol | `docs/deney_protokolu.md` ek |
| [x] Cmt 23 | 2 sa | ⏳ Ters yön eğitimleri (aug + noaug, 3 seed) | `runs/train/ext3_*` |
| [x] Paz 24 | 2 sa | 🤝 Ters yön iç doğrulama | `results/eval/*__ext3-val.json` |

Onaylanan dış kaynak eğitim için fazla küçükse bu durum danışmanla konuşulur. Ters yön yapılamazsa sınırlılık olarak rapora yazılır ve bu hafta tampon olur.

---

## AŞAMA 3 — İP3: Bağımsız veri kümesinde dış test (25 Ocak – 7 Şubat)

Model **yeniden eğitilmez**. Dış test kümesi yalnızca bu aşamada, bir kez kullanılır.

### Hafta 7 · 25–31 Ocak
| Gün | Süre | Görev | Çıktı |
|---|---|---|---|
| [x] Pzt 25 | 1 sa | 🤝 HF modellerinin dış testte değerlendirilmesi (6 model) | `results/eval/*__ext-test.json` |
| [x] Sal 26 | 1 sa | 🤝 (varsa) ters yön modellerinin HF iç testte değerlendirilmesi | `results/eval/*__hf3-test.json` |
| [x] Çar 27 | 1 sa | 🤝 `summarize.py`: ΔmAP@0.5 = iç − dış, ortalama ± std | `results/summary.md` |
| [x] Per 28 | 1 sa | 🧑 **Hipotez 1:** dış mAP@0.5 iç değerden düşük mü? | `results/hipotezler.md` |
| [x] Cum 29 | 1 sa | 🧑 **Hipotez 2:** en büyük kayıp Film sınıfında mı? | `results/hipotezler.md` |
| [x] Cmt 30 | 2 sa | 🧑 **Hipotez 3:** artırmalı modellerin ΔmAP'i daha mı düşük? (3 seed, ortalama ± std) | `results/hipotezler.md` |
| [x] Paz 31 | 2 sa | 🤝 Dış testte hata örnekleri; alan kayması görselleri (aynı sınıf, iki kaynak yan yana) | `results/figures/dis_hatalar/` |

### Hafta 8 · 1–7 Şubat: toparlama
| Gün | Süre | Görev | Çıktı |
|---|---|---|---|
| [x] Pzt 1 | 1 sa | 🧑 Sınırlılıklar: küçük veri, tek Roboflow kaynağı, kutu/poligon dönüşümü, dış veri değişikliği | `docs/sinirliliklar.md` |
| [x] Sal 2 | 1 sa | 🤝 README: kurulum, adım adım yeniden üretme komutları, sonuç tablosu | `README.md` |
| [x] Çar 3 | 1 sa | 🧑 Sonuç grafikleri (iç ve dış mAP çubuk grafiği, sınıf bazında) | `results/figures/` |
| [ ] Per 4 | 1 sa | 🧑 İP3 kapanış notu | `docs/IP3_rapor.md` ✅ **İP3 biter** |
| [x] Cum 5 | 1 sa | 🤝 Temiz bir klasörde baştan yeniden üretme testi | doğrulama |
| [x] Cmt 6 | 2 sa | 🧑 Danışman sunumu (5–8 slayt) | sunum |
| [x] Paz 7 | 2 sa | 🤝 GitHub sürümü `v0.1-ip3` + bir sonraki dönem (İP4 PyQt6 arayüzü) planı | GitHub release |

---

## AŞAMA 4 — İP4: Masaüstü uygulaması (8 – 28 Şubat)
Önerideki İP4 işleri. Tarihler planlanan haftalardır; işler 11 Aralık 2026'da öne çekilerek yapıldı.

| Hafta | Görev | Çıktı |
|---|---|---|
| [x] 8–14 Şubat | Fotoğraf yükleme, analiz, sınıf ve güven gösterimi, düşük güven uyarısı | `app/main.py` |
| [x] 8–14 Şubat | Klasörü toplu analiz ve CSV dışa aktarma | `app/core.py` |
| [x] 15–21 Şubat | Testler, bozuk fotoğraf ve ekran kartsız çalışma denemesi | `tests/` |
| [x] 15–21 Şubat | Okunur model adları, kullanım kılavuzu | `docs/kullanim_kilavuzu.md` |
| [x] 22–28 Şubat | İP1–İP3 ara kapanış notları, hata tabloları, sunum | `docs/IP*_rapor.md`, `docs/danisman_sunumu.pptx` |

**Açık kalanlar (Yusuf):** danışman onayı, makalelerin tam metni, uygulamanın danışmanla denenmesi.

---

## Açık konular
- **Sınav dönemi:** Ocak finallerin tarihlerini yaz; o haftalar hafifletilir (bu durumda Hafta 6 tampon olarak kullanılır).
- **Sagarmatha verisi:** yazarlardan cevap gelirse ek dış test olarak eklenir (rapordaki asıl plan). Cevap gelmezse alternatif veriyle devam edilir ve bu değişiklik raporda gerekçesiyle belirtilir.
- **Danışman onayı:** vSON'a göre alternatif kaynak ancak danışman onayıyla kullanılabilir. Onay gelmeden dış test sonucu "çapraz veri kümesi deneyi" olarak raporlanmaz.
