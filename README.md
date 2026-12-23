# K-Fold ve Train/Test Karşılaştırması (BTO 221, Konu 13)

## Problem
Tek bir train/test bölmesi modelin başarısını ne kadar güvenilir ölçer?

## Veri kaynağı
scikit-learn içindeki Breast Cancer Wisconsin (Diagnostic) veri seti (kaynak: UCI, CC BY 4.0, anonim): https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

Erişim tarihi: 22.12.2026

## Çalıştırma
    pip install -r requirements.txt
    python kfold.py

## Sonuçlar
| Metrik | Tek bölme (ort. ± std) | 5 katlı (ort. ± std) |
| --- | --- | --- |
| accuracy | 0.9816 ± 0.0105 | 0.9798 ± 0.0021 |
| precision | 0.9835 ± 0.0107 | 0.9785 ± 0.0029 |
| recall | 0.9875 ± 0.0153 | 0.9899 ± 0.0024 |
| f1 | 0.9854 ± 0.0084 | 0.9840 ± 0.0016 |

![Grafik](outputs/karsilastirma.png)

## Yorum
- Tek bölmede F1 skoru random_state değerine göre 0,9718 ile 1,0000 arasında değişti (std 0,0084).
- 5 katlı doğrulamada aralık 0,9819 ile 0,9875 oldu (std 0,0016), yani sonuç çok daha kararlıdır.
- Tek bölmede test kümesi yalnızca 114 örnektir; birkaç örneğin farklı düşmesi skoru değiştirir.
- Şanslı bir bölme F1 = 1,00 göstererek modeli kusursuzmuş gibi tanıtabilir.
- Bonus: ölçekleyici tüm veriye fit edildiğinde ortalama F1 0,9843, Pipeline ile 0,9840 çıktı. Fark çok küçüktür, ancak sızıntılı yöntem yine yanlıştır çünkü test verisinin ortalaması eğitime karışır. Pipeline ölçekleyiciyi her katta yalnızca eğitim parçasına fit ederek bunu önler.

## Sınırlılıklar
1. Tek veri seti ve tek model (Logistic Regression) denendi.
2. Yalnızca 10 random_state kullanıldı.
3. Veri küçük olduğu için sonuçlar başka veriye genellenemeyebilir.
