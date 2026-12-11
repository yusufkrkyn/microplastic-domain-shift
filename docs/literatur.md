# Literatür taraması (taslak, 11 Aralık 2026)

**Okunan bölüm** sütunu önemlidir: çoğu makalenin yalnızca özeti okunabildi. Rapora aktarmadan önce tam metinlere bakılmalı.

| Kaynak | Amaç ve yöntem | Veri | Bildirilen sonuç | Projemizle ilgisi | Okunan bölüm |
|---|---|---|---|---|---|
| [1] Hartmann vd. 2019 | Plastik atık için ortak tanım ve sınıflandırma çerçevesi | Veri kümesi yok | Boyut, şekil, renk ve köken sınıflandırıcı olarak önerilir; tanımlarda uzlaşı yok | Sınıf adlarının kaynaklar arasında neden uyuşmayabileceğini açıklar | Özet |
| [2] Shim vd. 2017 | Mikroplastik tanımlama yöntemleri derlemesi | Veri kümesi yok | (özetten sonuç alınamadı) | Elle/mikroskopla tanımlamanın arka planı | Yalnız künye |
| [3] Sami vd. 2026 | EfficientNet-B0 ile görme-dil modelini karşılaştırır | ~700 optik mikroskop görüntüsü | Şekil sınıflandırmada F1 %91,2 | Tek kaynakla sınıflandırma; biz tespit ve kaynaklar arası test yapıyoruz | Özet |
| [4] Shi vd. 2022 | U-Net / MultiResUNet bölütleme, VGG16 sınıflandırma | 237 SEM görüntüsü | Jaccard > 0,75; şekil doğruluğu %98,33 | SEM görüntüsü; optik mikroskoba doğrudan taşınmaz | Özet |
| [5] Lee vd. 2024 | Tespit ve bölütleme için veri kümesi | Atık su; yalnız fiber ve fragment | — | Film sınıfı yok, bu yüzden dış test için uygun değil | Makale sayfası |
| [6] Imbulgoda vd. 2026 | Tek kaynakla eğitimde genelleme yöntemlerini karşılaştırır | Genel görüntü veri kümeleri | Yöntemler biçem kaymasında işe yarıyor; arka plan ve bozulma kaymalarında sınırlı | Projemizin kuramsal dayanağı: tek kaynakla eğitim, arka plan değişimi | Özet |
| [8] Baniya vd. 2026 | YOLOv11n-seg ile toprakta mikroplastik | 309 görüntü, 386 örnek; filtre bazlı bölme | Maske mAP50 0,908 | Aynı üç sınıf; tam veri yayımlanmamış | Makale sayfası |
| [9] Yao vd. 2025 | MNv4-Conv-M-fpn ile bölütleme | 5.653 görüntü, 5 sınıf | Diğer yöntemlerden iyi olduğu bildiriliyor | Aynı üç sınıfı içerir; veri istek üzerine | Özet ve veri bölümü |
| [10] Redmon vd. 2016 | YOLO: tespiti tek ağla, tek adımda çözer | Genel nesne tespiti | 45 kare/sn; fotoğraftan resme geçişte de iyi genelliyor | Kullandığımız model ailesinin temeli | Özet |

## Boşluk
İncelenen mikroplastik çalışmaları ([3], [4], [8], [9]) okunabilen bölümlerine göre başarıyı kendi veri kaynakları içinde bildiriyor.
Bir kaynakta eğitilip **başka bir kaynakta yeniden eğitilmeden** test edilen sonuç görülmedi; tam metinler okununca kesinleştirilmeli.
Alan kayması literatürü [6] arka plan değişiminin zorlu olduğunu gösteriyor. Bu proje, bunu mikroplastik görüntülerinde ölçüyor.
