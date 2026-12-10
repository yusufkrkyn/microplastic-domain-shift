# Sonuçlar (ön deney)

ALL = 3 ortak sınıfın ortalaması. n = tekrar sayısı. aug/noaug = veri artırmalı/artırmasız.

| Eğitim | Koşul | Test | Sınıf | n | P | R | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|---|---|---|
| hf | aug | hf-test | ALL | 1 | 0.986 | 0.982 | 0.984 | 0.974 | 0.502 |
| hf | aug | hf-test | fiber | 1 | 0.997 | 1.000 | 0.998 | 1.000 | 0.621 |
| hf | aug | hf-test | film | 1 | 0.984 | 0.968 | 0.976 | 0.954 | 0.453 |
| hf | aug | hf-test | fragment | 1 | 0.977 | 0.980 | 0.978 | 0.968 | 0.431 |
| hf | aug | hf-val | ALL | 1 | 0.972 | 0.983 | 0.977 | 0.963 | 0.470 |
| hf | aug | hf-val | fiber | 1 | 0.998 | 1.000 | 0.999 | 1.000 | 0.614 |
| hf | aug | hf-val | film | 1 | 0.970 | 0.983 | 0.976 | 0.965 | 0.412 |
| hf | aug | hf-val | fragment | 1 | 0.947 | 0.965 | 0.956 | 0.923 | 0.384 |
| hf | aug | jh-test | ALL | 1 | 0.041 | 0.049 | 0.045 | 0.011 | 0.004 |
| hf | aug | jh-test | fiber | 1 | 0.114 | 0.142 | 0.126 | 0.032 | 0.011 |
| hf | aug | jh-test | film | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hf | aug | jh-test | fragment | 1 | 0.009 | 0.006 | 0.008 | 0.001 | 0.000 |
| hf | noaug | hf-test | ALL | 1 | 0.992 | 0.989 | 0.991 | 0.988 | 0.524 |
| hf | noaug | hf-test | fiber | 1 | 0.997 | 1.000 | 0.998 | 1.000 | 0.659 |
| hf | noaug | hf-test | film | 1 | 0.990 | 0.974 | 0.982 | 0.974 | 0.465 |
| hf | noaug | hf-test | fragment | 1 | 0.989 | 0.993 | 0.991 | 0.989 | 0.449 |
| hf | noaug | hf-val | ALL | 1 | 0.970 | 0.982 | 0.976 | 0.962 | 0.499 |
| hf | noaug | hf-val | fiber | 1 | 0.998 | 1.000 | 0.999 | 1.000 | 0.649 |
| hf | noaug | hf-val | film | 1 | 0.965 | 0.979 | 0.972 | 0.961 | 0.453 |
| hf | noaug | hf-val | fragment | 1 | 0.946 | 0.965 | 0.956 | 0.925 | 0.397 |
| hf | noaug | jh-test | ALL | 1 | 0.015 | 0.029 | 0.019 | 0.004 | 0.002 |
| hf | noaug | jh-test | fiber | 1 | 0.029 | 0.074 | 0.042 | 0.010 | 0.005 |
| hf | noaug | jh-test | film | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hf | noaug | jh-test | fragment | 1 | 0.015 | 0.013 | 0.014 | 0.001 | 0.000 |
| jh | aug | hf-test | ALL | 1 | 0.688 | 0.350 | 0.352 | 0.366 | 0.165 |
| jh | aug | hf-test | fiber | 1 | 0.912 | 0.928 | 0.920 | 0.936 | 0.438 |
| jh | aug | hf-test | film | 1 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| jh | aug | hf-test | fragment | 1 | 0.151 | 0.122 | 0.135 | 0.163 | 0.057 |
| jh | aug | jh-test | ALL | 1 | 0.719 | 0.673 | 0.691 | 0.727 | 0.463 |
| jh | aug | jh-test | fiber | 1 | 0.837 | 0.664 | 0.741 | 0.775 | 0.425 |
| jh | aug | jh-test | film | 1 | 0.577 | 0.682 | 0.625 | 0.683 | 0.487 |
| jh | aug | jh-test | fragment | 1 | 0.745 | 0.673 | 0.707 | 0.722 | 0.477 |
| jh | aug | jh-val | ALL | 1 | 0.734 | 0.718 | 0.726 | 0.721 | 0.449 |
| jh | aug | jh-val | fiber | 1 | 0.805 | 0.780 | 0.792 | 0.804 | 0.435 |
| jh | aug | jh-val | film | 1 | 0.656 | 0.667 | 0.661 | 0.615 | 0.437 |
| jh | aug | jh-val | fragment | 1 | 0.743 | 0.706 | 0.724 | 0.744 | 0.474 |
| jh | noaug | hf-test | ALL | 1 | 0.623 | 0.231 | 0.234 | 0.252 | 0.109 |
| jh | noaug | hf-test | fiber | 1 | 0.625 | 0.660 | 0.642 | 0.733 | 0.320 |
| jh | noaug | hf-test | film | 1 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| jh | noaug | hf-test | fragment | 1 | 0.244 | 0.034 | 0.060 | 0.022 | 0.006 |
| jh | noaug | jh-test | ALL | 1 | 0.619 | 0.526 | 0.566 | 0.499 | 0.326 |
| jh | noaug | jh-test | fiber | 1 | 0.643 | 0.488 | 0.555 | 0.526 | 0.300 |
| jh | noaug | jh-test | film | 1 | 0.518 | 0.545 | 0.531 | 0.376 | 0.267 |
| jh | noaug | jh-test | fragment | 1 | 0.696 | 0.544 | 0.611 | 0.595 | 0.411 |
| jh | noaug | jh-val | ALL | 1 | 0.768 | 0.540 | 0.632 | 0.608 | 0.387 |
| jh | noaug | jh-val | fiber | 1 | 0.643 | 0.538 | 0.586 | 0.573 | 0.325 |
| jh | noaug | jh-val | film | 1 | 0.864 | 0.532 | 0.659 | 0.620 | 0.403 |
| jh | noaug | jh-val | fragment | 1 | 0.798 | 0.551 | 0.652 | 0.631 | 0.433 |

## ΔmAP@0.5 (iç test − dış test)

| Eğitim | Koşul | Sınıf | n | ΔmAP@0.5 |
|---|---|---|---|---|
| hf | aug | ALL | 1 | 0.963 |
| hf | aug | fiber | 1 | 0.968 |
| hf | aug | film | 1 | 0.954 |
| hf | aug | fragment | 1 | 0.967 |
| hf | noaug | ALL | 1 | 0.984 |
| hf | noaug | fiber | 1 | 0.990 |
| hf | noaug | film | 1 | 0.974 |
| hf | noaug | fragment | 1 | 0.988 |
| jh | aug | ALL | 1 | 0.361 |
| jh | aug | fiber | 1 | -0.161 |
| jh | aug | film | 1 | 0.683 |
| jh | aug | fragment | 1 | 0.560 |
| jh | noaug | ALL | 1 | 0.247 |
| jh | noaug | fiber | 1 | -0.207 |
| jh | noaug | film | 1 | 0.376 |
| jh | noaug | fragment | 1 | 0.573 |
