"""K-Fold ve train/test karşılaştırması (BGP 215, konu 13)."""
import os                                   # klasör oluşturmak için
import matplotlib
matplotlib.use("Agg")                       # grafiği ekran açmadan kaydet
import matplotlib.pyplot as plt
import pandas as pd                         # tablo işlemleri
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

METRIKLER = ["accuracy", "precision", "recall", "f1"]
TOHUMLAR = range(10)                        # 10 farklı random_state


def model_kur():
    """Önce ölçekleyen, sonra sınıflandıran tek bir akış (Pipeline)."""
    return Pipeline([("olcek", StandardScaler()),
                     ("model", LogisticRegression(max_iter=1000))])


def tek_bolme(X, y, tohum):
    """Veriyi bir kez %80 eğitim, %20 test olarak böler."""
    X_egitim, X_test, y_egitim, y_test = train_test_split(
        X, y, test_size=0.2, random_state=tohum, stratify=y)
    model = model_kur().fit(X_egitim, y_egitim)
    tahmin = model.predict(X_test)
    return {"accuracy": accuracy_score(y_test, tahmin),
            "precision": precision_score(y_test, tahmin),
            "recall": recall_score(y_test, tahmin),
            "f1": f1_score(y_test, tahmin)}


def bes_kat(X, y, tohum, model=None):
    """Veriyi 5 parçaya böler; her parça bir kez test olur, ortalama alınır."""
    katlar = StratifiedKFold(n_splits=5, shuffle=True, random_state=tohum)
    if model is None:
        model = model_kur()
    sonuc = cross_validate(model, X, y, cv=katlar, scoring=METRIKLER)
    return {m: sonuc["test_" + m].mean() for m in METRIKLER}


def sizinti_deneyi(X, y):
    """Bonus: ölçekleyiciyi tüm veriye fit etmek (yanlış) ile Pipeline (doğru)."""
    X_sizintili = StandardScaler().fit_transform(X)   # test verisini de görüyor
    satirlar = []
    for t in TOHUMLAR:
        yanlis = bes_kat(X_sizintili, y, t, LogisticRegression(max_iter=1000))
        dogru = bes_kat(X, y, t)
        satirlar.append({"random_state": t, "sizintili_f1": yanlis["f1"],
                         "pipeline_f1": dogru["f1"]})
    return pd.DataFrame(satirlar)


def main():
    os.makedirs("outputs", exist_ok=True)
    X, y = load_breast_cancer(return_X_y=True)        # 569 örnek, 30 özellik

    # Her random_state için iki yöntemi de çalıştır
    satirlar = []
    for t in TOHUMLAR:
        for ad, fonk in [("tek_bolme", tek_bolme), ("5_kat", bes_kat)]:
            satirlar.append({"yontem": ad, "random_state": t, **fonk(X, y, t)})
    tum = pd.DataFrame(satirlar)
    tum.round(4).to_csv("outputs/tum_sonuclar.csv", index=False)

    # Özet: ortalama, standart sapma, en düşük, en yüksek
    ozet = tum.groupby("yontem")[METRIKLER].agg(["mean", "std", "min", "max"]).T
    ozet.round(4).to_csv("outputs/ozet_tablo.csv")

    sizinti = sizinti_deneyi(X, y)
    sizinti.round(4).to_csv("outputs/sizinti.csv", index=False)

    # Grafik: her random_state'te F1 ne kadar oynuyor?
    for ad in ["tek_bolme", "5_kat"]:
        parca = tum[tum["yontem"] == ad]
        plt.plot(parca["random_state"], parca["f1"], marker="o", label=ad)
    plt.xlabel("random_state")
    plt.ylabel("F1 skoru")
    plt.title("Tek bölme ve 5 katlı doğrulama")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("outputs/karsilastirma.png", dpi=150)

    print(ozet.round(4))
    print("Sızıntılı F1:", round(sizinti["sizintili_f1"].mean(), 4))
    print("Pipeline F1 :", round(sizinti["pipeline_f1"].mean(), 4))


if __name__ == "__main__":
    main()
