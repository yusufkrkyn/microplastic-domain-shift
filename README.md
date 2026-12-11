# Mikroplastik görüntülerinde YOLO modellerinin farklı veri kümelerine genellenebilirliği

TÜBİTAK 2209-A araştırma projesi · Malatya Turgut Özal Üniversitesi
Yürütücü: Yusuf Azad Karakoyun · Danışman: Dr. Öğr. Üyesi Merve Kesim Önal

Bir kaynaktaki mikroskop fotoğraflarıyla eğitilen model, **başka bir kaynağın** fotoğraflarında ne kadar başarılı?
Proje bunu Fiber, Film ve Fragment sınıfları için iki yönlü olarak ölçer.

![Uygulama](results/figures/uygulama.png)
*Ekrandaki fotoğraf modelin kendi kaynağından (HF); yeni bir kaynakta sonuç bu kadar iyi değildir.*

## İlk sonuç
![İç ve dış test sonuçları](results/figures/ic_dis_map50.png)

Modelin kendi kaynağındaki yüksek puanı, görmediği kaynakta korunmadı. Ayrıntı: [sonuçlar ve hipotezler](docs/sonuclar.md).

## Uygulamayı açma (Windows)
`baslat.bat` dosyasına çift tıklayın → **Fotoğraf Yükle** → **Analiz Et**.
Ayrıntı: [kullanım kılavuzu](docs/kullanim_kilavuzu.md). En az bir eğitilmiş model gerekir (model dosyaları depoda değildir).

## Kurulum
```powershell
py -3.11 -m venv "$HOME\.venvs\mpds"
& "$HOME\.venvs\mpds\Scripts\Activate.ps1"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Deneyi tekrar üretme
Ham veriler `data/raw/hf_amateurmind/extracted` ve `data/raw/jhwang/{images,labels}` klasörlerine konur
(kaynaklar: [docs/dis_veri_adaylari.md](docs/dis_veri_adaylari.md)).
```powershell
python scripts/prepare_data.py   # veriyi ortak biçime çevirir
python scripts/check_scene.py    # ezber riskini ölçer
python scripts/run_all.py        # 12 eğitim + iç/dış testler
python scripts/make_figures.py   # grafikler
python -m pytest tests
```

## Belgeler
- [Çalışma planı](PLAN.md)
- [Veri doğrulama sonuçları](docs/veri_dogrulama.md): **HF kaynağı neredeyse tek sahneden oluşuyor; sonuçları okurken önemli**
- Ara kapanış notları: [İP1](docs/IP1_rapor.md) · [İP2](docs/IP2_rapor.md) · [İP3](docs/IP3_rapor.md)
- [Yeniden üretme denetimi](docs/yeniden_uretme.md) · [Sınırlılıklar](docs/sinirliliklar.md) · [Danışman sunumu](docs/danisman_sunumu.pptx)
- [Literatür taraması](docs/literatur.md)
- **[Sonuçlar ve hipotezler](docs/sonuclar.md)** · [ayrıntılı tablo](results/summary.md)

Dış veri kaynağı danışman onayı beklediği için sonuçlar şimdilik **ön deney** niteliğindedir.
Görüntüden kimyasal polimer türü belirlenmez.
