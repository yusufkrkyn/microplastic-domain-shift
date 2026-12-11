# Ön deney sonuçları (İP2 ve İP3, 11 Aralık 2026)

12 eğitim: 2 kaynak × artırmalı/artırmasız × 3 tekrar. YOLOv8n, 640×640, en fazla 50 epok, AdamW (lr 0,001), batch 8.
Model seçimi yalnız kendi doğrulama bölümüyle yapıldı; dış testte yeniden eğitim yok.
Ayrıntılı tablo: [`results/summary.md`](../results/summary.md).

> **Durum: ön deney.** jhwang kaynağı danışman onayı bekliyor. HF kaynağı fiilen tek sahne olduğu için
> HF iç test puanı büyük ölçüde ezber ölçer (bkz. [veri_dogrulama.md](veri_dogrulama.md)).

## Genel sonuç (mAP@0.5, 3 tekrarın ortalaması ± std)
| Eğitim | Artırma | İç test | Dış test | ΔmAP@0.5 |
|---|---|---|---|---|
| HF | var | 0,978 ± 0,004 | 0,014 ± 0,003 | 0,964 ± 0,002 |
| HF | yok | 0,980 ± 0,008 | 0,007 ± 0,003 | 0,973 ± 0,011 |
| jhwang | var | **0,724 ± 0,014** | **0,337 ± 0,028** | 0,387 ± 0,023 |
| jhwang | yok | 0,551 ± 0,050 | 0,156 ± 0,083 | 0,395 ± 0,129 |

## Hipotezler
**H1 (dış test < iç test): destekleniyor.** 12 eğitimin hepsinde genel mAP@0.5 dış testte daha düşük.
Sınıf düzeyinde istisna: artırmalı jhwang modellerinde fiber dış testte daha yüksek (0,901 / 0,770). HF'deki lif
sayısı az ve lifler belirgin olduğu için bu "kolay test" etkisi olabilir.

**H2 (en büyük kayıp Film'de): desteklenmiyor.** Film, 12 eğitimin yalnızca 3'ünde en çok kaybeden sınıf.
jhwang modellerinde film ve fragment kayıpları birbirine yakın. HF modellerinde tüm sınıflar dışarıda sıfıra
yakın olduğu için sınıflar ayırt edilemiyor. Film dış testte hep 0,000; ancak iki kaynaktaki "film" tanımının
aynı olduğu doğrulanmadı ve jhwang testinde yalnız 22 film kutusu var.

**H3 (artırma ΔmAP'i düşürür): kanıt yetersiz.** Fark beklenen yönde ama çok küçük (0,009 ve 0,008) ve tekrarlar
arası değişkenliğin içinde. Buna karşılık artırma jhwang modellerinde **dış test puanını** yükseltti
(0,156 → 0,337; üç artırmalı tekrarın hepsi üç artırmasızdan iyi). ΔmAP bunu göstermiyor, çünkü iç puan da
yükseldi. Bu nedenle ΔmAP yanında dış mAP de raporlanmalı.

## Hata analizi (ilk tekrar, artırmalı, güven ≥ 0,25)
- **jhwang → HF:** 139 fiberin 116'sı doğru. 155 filmden 29'u "fragment" sanıldı, 126'sı kaçırıldı. 147 fragmentin hepsi kaçırıldı.
- **HF → jhwang:** 372 görüntüde 4.542 olmayan parçacık üretildi; model tanımadığı arka planı parçacık sanıyor.

## Olası bir neden: parçacık boyutu
Ortanca parçacık alanı HF'de fotoğrafın %0,3–1,0'i, jhwang'da %2,7–10,2'si. Kaybın bir kısmı bundan gelebilir;
bu deney nedenleri ayırmadığı için kesin değildir.

![Veri karşılaştırması](../results/figures/veri_karsilastirma.png)
![Hata tabloları](../results/figures/karisiklik.png)

## Sınırlılıklar
Tam liste: [sinirliliklar.md](sinirliliklar.md)

1. HF tek sahne: hem HF iç testi hem de HF üzerinde yapılan dış test dar kapsamlıdır.
2. jhwang görüntülerinin kökeni belgelenmemiş; danışman onayı yok.
3. Üç tekrar az; istatistiksel anlamlılık testi yapılmadı.
4. Artırmalı jhwang eğitimleri 50 epok sınırına kadar sürdü; daha uzun eğitimle iyileşebilir.
5. Sınıf tanımlarının iki kaynakta aynı olduğu uzmanca doğrulanmadı.

## Maliyet
Eğitim (RTX 3050, 4 GB): HF 1,5–4 dk, jhwang 14–19 dk. Model ~6,5 MB. Tek görüntü çıkarımı GPU'da ~5,6 ms.
