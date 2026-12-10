# YOLO temelleri (kısa not)

- **Sınırlayıcı kutu:** Parçacığın etrafındaki dikdörtgen. Modelin görevi kutuyu çizmek ve türünü söylemektir.
- **IoU:** Modelin kutusu ile doğru kutunun örtüşmesi: kesişim / birleşim. 1 = birebir, 0 = hiç değmiyor.
- **Kesinlik (precision):** "Buldum" dediklerinin kaçı doğru? 10 tahminin 8'i doğruysa 0,80.
- **Duyarlılık (recall):** Gerçekte var olanların kaçını buldu? 16 parçacığın 8'ini bulduysa 0,50.
- **F1:** İkisinin dengeli ortalaması. Bu örnekte 2·0,8·0,5 / (0,8+0,5) ≈ 0,62.
- **mAP@0.5:** Kutu en az %50 örtüşüyorsa doğru sayılır; tüm güven eşikleri ve sınıflar üzerinden ortalama başarı.
- **mAP@0.5:0.95:** Aynı ölçü, ama örtüşme şartı 0,50'den 0,95'e kadar sıkılaştırılarak ortalanır. Hep daha düşüktür.
- **Alan kayması:** Model A laboratuvarının fotoğraflarında iyi, B'ninkilerde kötüyse sebep genellikle budur.
- **ΔmAP@0.5:** iç test − dış test. Büyükse model genelleyemiyor demektir. Bu projenin ana ölçüsü.
