# İP3 ara kapanış notu: bağımsız kaynakta dış test

**Durum:** İki yön de ön deney olarak test edildi. Model dış kaynakta yeniden eğitilmedi.

![İç ve dış test](../results/figures/ic_dis_map50.png)
![Sınıflara göre](../results/figures/sinif_map50.png)
![Hata tabloları](../results/figures/karisiklik.png)

- **H1 (dış < iç): destekleniyor.** 12 modelin hepsinde.
- **H2 (en büyük kayıp Film'de): desteklenmiyor.** 12 modelin yalnız 3'ünde.
- **H3 (artırma ΔmAP'i düşürür): kanıt yetersiz.** Fark 0,009 ve 0,008. Ancak jhwang'da dış mAP 0,156 → 0,337 oldu.

Ayrıntı ve hata analizi: [sonuclar.md](sonuclar.md) · Yorum sınırları: [sinirliliklar.md](sinirliliklar.md)

**Kesinleşmesi için:** danışman onayı. Kaynak değişirse `run_all.py` yeniden çalıştırılır.
