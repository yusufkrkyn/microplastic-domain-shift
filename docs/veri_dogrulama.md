# İP1: Veri doğrulama sonuçları (11 Aralık 2026)

## Kullanılan iki kaynak
| | HF `amateurmind` | GitHub `jhwang-spci` |
|---|---|---|
| Lisans (depoda yazan) | MIT | Apache-2.0 (görüntülerin asıl kökeni belirsiz) |
| Kullanılan görüntü | 401 (1.646 görüntü yalnız genel sınıf içerdiği için dışlandı) | 2.478 |
| Eğitim / doğrulama / test | 273 / 81 / 47 | 1.734 / 372 / 372 |
| Fiber / Film / Fragment (toplam kutu) | 1.153 / 1.205 / 1.190 | 1.127 / **160** / 1.030 |

**Durum:** jhwang kaynağı danışman onayı bekleyen geçici adaydır. Onaya kadar sonuçlar **ön deney** sayılır.

## Sınıf eşleştirme
| Ortak sınıf | HF | jhwang |
|---|---|---|
| 0 fiber | fiber | fiber |
| 1 film | film | film |
| 2 fragment | fragment | fragment |
| 3 other (metriklere katılmaz) | pallet | sphere, foam |

`other` eğitimde tutulur; silinseydi model peletleri arka plan diye öğrenirdi. HF'de pelet içeren görüntüler
atılsaydı 401 görüntüden yalnızca 16'sı kalırdı.

## Önemli bulgular
1. **HF fiilen tek sahnedir.** Görüntüler hep aynı mikroskop alanıdır. Doğrulama ve test fiber kutularının
   %97'si, film ve fragment kutularının %81–85'i eğitimde aynı sınıf ve konumda (IoU > 0,8) bulunur
   (`results/data/ezber_riski.json`). Bu yüzden **HF iç test başarısı genelleme değil, büyük ölçüde ezber ölçer.**
   Dosya adına göre bakıldığında sızıntı görünmez.
2. **jhwang'da gizli kopyalar vardı.** Aynı görüntünün gri tonlu/döndürülmüş kopyaları bulunuyor. Benzer görüntüler
   gruplanıp aynı bölüme kondu; bölümler arası şüpheli çift 19'dan 1'e indi (kalan, iki farklı parçacık).
   Kırpma gibi başka türde kopyalar kalmış olabilir.
3. **İki kaynak arasında kopya bulunmadı** (md5 ve phash).
4. **Film zayıf:** jhwang testinde yalnızca 22 film kutusu var; film sonuçları temkinli yorumlanmalı.
5. Sagarmatha'nın tam görüntü ve etiketleri yayımlanmamış (bkz. `dis_veri_adaylari.md`).
