# Dış test için aday veri kümeleri (ön tarama, 8 Aralık 2026)

vSON raporuna göre alternatif kaynak **danışman onayıyla** seçilir. Bu tablo, Hafta 1 Pazar günü verilecek kararın girdisidir. Her satırın doğrulama durumu ayrıca belirtilmiştir.

## Asıl aday
| Kaynak | Durum |
|---|---|
| Baniya vd. 2026, Sagarmatha ([makale](https://doi.org/10.3390/microplastics5030145), [GitHub](https://github.com/simonspurs/Microplastic-)) | ❌ Tam veri yayımlanmamış. Depoda kod, 6 adet `.pt` ağırlığı ve 1 örnek görüntü var; etiket dosyası ve LICENSE yok. Ek materyal tek bir PDF. → Yazarlardan talep edilecek. |

## Alternatifler
| # | Kaynak | Sınıflar | Lisans | Erişim | Not |
|---|---|---|---|---|---|
| 1 | [jhwang-spci/microplastic-object-detection](https://github.com/jhwang-spci/microplastic-object-detection) (GitHub) | foam, **fiber, film**, sphere, **fragment** | Apache-2.0 (depoda) | ✅ Girişsiz, ~74 MB | 2.478 görüntü (yalnızca train bölümünün görüntüleri var), 600×600. Fiber 1.127, **Film 160**, Fragment 1.030 örnek. Makale ve köken bilgisi yok; birkaç kaynaktan derlenmiş görünüyor, bir Roboflow projesinin yeniden yüklemesi olabilir (lisans hakkı belirsiz). İki yönlü eğitim için yeterli büyüklükte. **HF ile phash yineleme kontrolü gerekli.** |
| 2 | [andreusv/Microplastic-Fragments-WWTP-Dataset](https://huggingface.co/datasets/andreusv/Microplastic-Fragments-WWTP-Dataset) (HF) | yalnızca **fragment** | CC BY 4.0 | ✅ Girişsiz, ~1,3 GB | 2.010 görüntü, Leica S APO stereomikroskop, Valencia arıtma tesisi. Kökeni çok iyi belgelenmiş, ama tek sınıf: yalnızca Fragment için ek dış test olabilir. |
| 3 | Lee vd. 2024 ([makale](https://doi.org/10.3390/microplastics3020016), [GitHub](https://github.com/gompanghee/Microplastics-in-Sewage)) | fiber, fragment (**film yok**) | CC BY-NC-SA | Google Drive (indirilmedi) | TFRecord / npz karo formatı; YOLO'ya dönüşüm zahmetli. |
| 4 | Zenodo 23077899, "Soil Microplastic Multiscale Image Dataset" (EcoLens, 2026) | **fiber, film, fragment** (tam eşleşme) | CC BY 4.0 | 🔒 Kısıtlı erişim (talep gerekir) | ZEISS Stemi 305, 10×; mikroskop kırpıntıları 250/137/241. Bilimsel olarak en uygun aday; Zenodo'dan erişim talep edilmeli. |
| 5 | Yao vd. 2025 ([makale](https://doi.org/10.3390/toxics13121018)) | sphere, fragment, fiber, film, foam | — | Yalnızca istek üzerine | 5.653 görüntü. Yazarlardan istenebilir. |

## Bağımsız DEĞİL (kullanılmaz)
- Roboflow "microplastic_100" ve çatalları, `arsanchai-su/MicroPlasticObjectDetectionDatasets`: HF eğitim verisindeki `kueranan_*` görüntüleriyle aynı aile.

## Önerilen yol (danışmana sunulacak)
1. Sagarmatha yazarlarına ve EcoLens (Zenodo) için erişim talebi gönderilir.
2. Beklerken **#1** ön aday olarak indirilir, HF ile phash yineleme kontrolünden geçirilir; köken belirsizliği sınırlılık olarak yazılır.
3. **#2**, yalnızca Fragment için ikinci ve iyi belgelenmiş bir dış test olarak eklenebilir.
