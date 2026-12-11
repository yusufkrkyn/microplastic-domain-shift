# Uygulama kullanım kılavuzu

![Uygulama](../results/figures/uygulama.png)
*Ekrandaki fotoğraf modelin kendi kaynağından (HF); yeni bir kaynakta sonuç bu kadar iyi değildir.*

1. `baslat.bat` dosyasına çift tıklayın. Pencerenin açılması 10–20 saniye sürebilir.
2. **Fotoğraf Yükle** ile mikroskop fotoğrafını seçin (ya da soldaki alana sürükleyin).
3. **Analiz Et**'e basın. Kutular, toplam sayı ve türlere göre dağılım görünür.
4. **En düşük güven** kaydırıcısı, hangi tahminlerin gösterileceğini belirler.
5. **Resmi Kaydet** kutulu fotoğrafı, **CSV Kaydet** Excel tablosunu kaydeder.
6. **Klasörü Analiz Et** bir klasördeki tüm fotoğrafları tek CSV'ye yazar. Açılamayan fotoğraf atlanır.

| Gördüğünüz | Anlamı |
|---|---|
| Düz çizgili kutu | Güven %50 ve üstü |
| Kesik çizgili kutu ve `?` | Güven %50'nin altında; gözle kontrol edin |
| "Parçacık bulunamadı" | Model bulamadı; parçacık yok demek değildir |

## Danışmana gösterirken
- Varsayılan model (jhwang, artırmalı) kullanılmalı. HF modeli yeni fotoğraflarda çok sayıda olmayan parçacık işaretler.
- `data/processed/jh/test/images` klasöründeki fotoğraflar modelin eğitimde görmediği fotoğraflardır.
- Sonuçlar ön tarama içindir; kimyasal polimer türünü göstermez.

## Sorun olursa
| Sorun | Çözüm |
|---|---|
| "Python ortamı bulunamadı" | README'deki kurulum adımlarını uygulayın |
| Model listesi boş | `runs/train` ya da `models` klasöründe eğitilmiş model yok |
| CSV kaydedilemedi | Dosya Excel'de açıksa kapatın |
| Ekran kartı yok | Uygulama işlemciyle de çalışır, biraz yavaş olur |
