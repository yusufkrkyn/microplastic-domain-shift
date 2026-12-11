# Transfer öğrenme, erken durdurma ve veri artırma (kısa not)

## Transfer öğrenme (yolov8n.pt)
- `scripts/train.py` eğitimi sıfırdan değil, önceden eğitilmiş `yolov8n.pt` ağırlıklarıyla (`pretrained=True`) başlatır.
- Model kenar, doku ve şekil bulmayı zaten bildiği için küçük veri setlerinde daha hızlı uyum sağlar (640×640, AdamW `lr0=0.001`, batch 8).
- **Örnek:** Rastgele ağırlıkla 100+ epok gerekecek bir mikroplastik görevinde hazır ağırlıkla onlarca epokta anlamlı kutular çıkar (örnek).

## Erken durdurma (patience=10, en fazla 50 epok)
- Eğitim en fazla `epochs=50` sürer; `patience=10` nedeniyle doğrulama başarısı art arda 10 epok iyileşmezse durur.
- Amaç gereksiz eğitimi ve ezberi kesmek, en iyi doğrulama epokunu (`best.pt`) korumaktır.
- **Örnek:** En iyi sonuç 18. epokta geldiyse ve 28. epoğa kadar geçilmediyse eğitim 28. epokta durur (örnek).
- `docs/sonuclar.md` notu: Artırmalı jhwang eğitimleri 50 epok sınırına kadar sürdü.

## scripts/train.py içinde veri artırma
- Koşullar arası farkı temiz tutmak için `mosaic`, `mixup`, `copy_paste`, `erasing` ve `auto_augment` hem `aug` hem `noaug` koşulunda kapalıdır.
- Yalnız `aug` koşulunda kontrollü artırmalar açılır: döndürme (`degrees=15.0`), yatay/dikey çevirme (`fliplr=0.5`, `flipud=0.5`), ölçekleme (`scale=0.2`), kaydırma (`translate=0.1`) ve doygunluk/parlaklık (`hsv_s=0.3`, `hsv_v=0.3`, `hsv_h=0.0`).
- `docs/sonuclar.md` bulgusu: Artırma, jhwang modellerinde dış test mAP@0.5 ortalamasını **0,156**'dan **0,337**'ye çıkardı (üç tekrarın hepsi artırmasızdan iyi).

## Dış test seti neden ayar için kullanılmaz?
- Model seçimi (`best.pt`) ve ayarlar yalnızca eğitim kaynağının kendi doğrulama bölümüyle yapılır; dış testte yeniden eğitim veya ayar yapılmaz.
- Dış test sonucuna bakarak parametre değiştirilirse test verisi dolaylı olarak seçime sızar ve alan kayması ölçümü geçersizleşir.
- **Örnek:** Dış test puanına bakıp döndürme açısını değiştirerek yeni model seçmek (örnek) gerçek genelleme başarısını yapay olarak yüksek gösterir.

## 5 maddelik kontrol listesi
1. Başlangıç ağırlığı önceden eğitilmiş `yolov8n.pt` mi (`pretrained=True`)?
2. Giriş boyutu (640×640), batch (8) ve seed (0, 1, 2) sabit tutuldu mu?
3. `aug` / `noaug` dışında `mosaic` ve `mixup` gibi karıştırmalar kapalı mı?
4. `best.pt` seçimi yalnızca eğitim kaynağının `val` bölümüyle mi yapıldı?
5. Dış test seti yalnızca son ölçüm için mi kullanıldı (ayar yapılmadı mı)?
