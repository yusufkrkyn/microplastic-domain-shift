# Eğitim çıktıları ve results.csv (kısa not)

Ultralytics eğitimi `runs/train/<kosu>/results.csv` dosyasına her epok sonunda bir satır yazar.

## results.csv sütunları
- **epoch:** Kaçıncı eğitim turunda olunduğu (bu projede en fazla 50).
- **box_loss (train vs val):** Kutunun konum ve boyut hatası. Düşük olması iyidir.
- **cls_loss (train vs val):** Parçacığın türünü (sınıfını) bilme hatası.
- **dfl_loss (train vs val):** Kutu kenarlarının ince ayar hatası.
- **train ve val farkı:** `train/*` eğitim verisindeki, `val/*` doğrulama verisindeki hatadır. İkisi birlikte düşmelidir.
- **metrics sütunları:** `precision(B)`, `recall(B)`, `mAP50(B)` ve `mAP50-95(B)`. Doğrulama setindeki epok sonu başarısını gösterir.
- **Örnek okuma:** `epoch=12`, `train/box_loss=0,65`, `val/box_loss=0,72`, `mAP50(B)=0,70` (örnek) ise model hâlâ öğreniyor demektir.

## Aşırı öğrenme (ezber) nasıl görünür?
- `train/*` kayıpları düşmeye devam ederken `val/*` kayıpları yükselmeye başlar ve `mAP50(B)` durur ya da düşer.
- **Örnek:** 15. epoktan 30. epoğa `train/box_loss` 0,60'tan 0,30'a inerken `val/box_loss` 0,70'ten 1,05'e çıkıyorsa (örnek) model eğitim görüntülerini ezberliyordur.

## best.pt ve last.pt farkı
- **best.pt:** Doğrulama puanı en yüksek epokta kaydedilen ağırlıklardır. `scripts/train.py` bunu `weights/best.pt` yolundan alır ve model seçiminde bunu kullanır.
- **last.pt:** Eğitimin durduğu son epoktaki ağırlıklardır. Son epoklarda ezber başladıysa `best.pt`'den daha kötü olabilir.

## HF'deki yüksek puan neden genelleme demek değildir?
- `docs/sonuclar.md` tablosuna göre HF modelleri iç testte **0,978** (artırmalı) ve **0,980** (artırmasız) mAP@0.5 aldı, ama dış testte **0,014** ve **0,007**'ye düştü (ΔmAP@0.5: **0,964** ve **0,973**).
- HF kaynağı fiilen tek sahne olduğu için `val` ve iç test aynı sahnenin benzer görüntüleridir; yüksek puan arka planı ve sahneyi ezberlemekten gelir.
- Dış testte (HF → jhwang) model 372 görüntüde **4.542** olmayan parçacık üretti; yani tanımadığı arka planı parçacık sandı.
