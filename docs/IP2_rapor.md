# İP2 ara kapanış notu: eğitim ve iç doğrulama

**Durum:** 12 eğitim ön deney olarak tamamlandı. Ayarlar donduruldu; dış test görüldüğü için artık değiştirilmemeli.

## Dondurulan ayarlar
YOLOv8n (önceden eğitilmiş), 640×640, en fazla 50 epok, patience 10, batch 8, AdamW (lr 0,001), AMP, tekrar 0/1/2.
Mosaic ve mixup kapalı. Model seçimi yalnız kaynağın doğrulama bölümüyle.

## İç test (3 tekrar, ortalama ± std)
| Eğitim | Artırma | P | R | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|
| HF | var | 0,987 | 0,985 | 0,986 | 0,978 ± 0,004 | 0,509 ± 0,008 |
| HF | yok | 0,989 | 0,986 | 0,988 | 0,980 ± 0,008 | 0,525 ± 0,002 |
| jhwang | var | 0,739 | 0,657 | 0,689 | 0,724 ± 0,014 | 0,447 ± 0,026 |
| jhwang | yok | 0,624 | 0,540 | 0,563 | 0,551 ± 0,050 | 0,371 ± 0,045 |

**Yorum:** HF puanı ezber nedeniyle şişkindir. jhwang'da artırma iç test başarısını belirgin yükseltti.
Eğitim süresi HF 1,5–4 dk, jhwang 14–19 dk (RTX 3050); model ~6,5 MB; çıkarım ~5,6 ms/görüntü.
