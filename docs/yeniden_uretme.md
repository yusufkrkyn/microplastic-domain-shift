# Yeniden üretme denetimi (11 Aralık 2026)

Depo boş bir klasöre kopyalandı, ham veri eklendi ve adımlar baştan çalıştırıldı (aynı bilgisayar, aynı Python ortamı).

| Adım | Sonuç |
|---|---|
| Otomatik testler | Geçti |
| Veri hazırlama | Etiket ve görüntülerin hepsi birebir aynı (5.760 dosya) |
| `hf_aug_s0` eğitimi, iki test | Doğruluk puanları birebir aynı |
| `jh_aug_s0` eğitimi, iki test | Doğruluk puanları birebir aynı |

Diğer 10 eğitim yeniden çalıştırılmadı. Farklı ekran kartı ya da sürümlerde küçük farklar çıkabilir.
Sürümler: Python 3.11, torch 2.5.1+cu121, ultralytics 8.4.230.
