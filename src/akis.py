# Bir yöntem için öznitelik çıkarımı, seçim ve D01-D16 tahminleri (test metrikleri ayrı adımda)
import json

import numpy as np
import pandas as pd

from .ayarlar import SONUC, TUM, DOKU, SEKIL_OZ
from . import isleme as I, deneyler as E, analiz as A


def oznitelikleri_cikar(yontem, split_df, aralik):
    """cells_{yontem}.csv: 24 öznitelik + D15 için çekirdek içi normalize doku (n_ önekli)."""
    sp = split_df[split_df.split != "tampon"]
    cek = I.oznitelik_tablosu(yontem, sp, aralik)
    d15 = I.oznitelik_tablosu(yontem, sp, aralik, cekirdek_ici=True)
    assert (cek.ornek_id.values == d15.ornek_id.values).all()
    for c in DOKU:
        cek[f"n_{c}"] = d15[c].values
    cek["cekirdek_min"], cek["cekirdek_maks"] = d15.cekirdek_min.values, d15.cekirdek_maks.values
    cek["n_sabit"] = (d15.cekirdek_min == d15.cekirdek_maks).values
    return cek


def tahminler(yontem, cek, split_df):
    """Doğrulama ve test için D01-D16 tahminleri. Merkezler ve ölçekleme yalnız geliştirmede."""
    sp = split_df[split_df.split != "tampon"]
    dev, gruplar = cek[cek.split == "dev"], {g: cek[cek.split == g] for g in ["val", "test"]}
    kare_listesi = {g: list(zip(sp[sp.split == g].sequence, sp[sp.split == g].frame)) for g in ["val", "test"]}
    satir, kayit = [], {}

    def cek_kaydet(deney, sonuc, ek=None):
        for g, (tah, d0, d1) in sonuc.items():
            df = gruplar[g]
            for k, (_, r) in enumerate(df.iterrows()):
                satir.append(dict(yontem=yontem, deney=deney, grup=g, birim="cekirdek", ornek_id=r.ornek_id,
                                  sequence=r.sequence, frame=int(r.frame), nesne=int(r.nesne), gercek=int(r.label),
                                  tahmin=int(tah[k]), d0=float(d0[k]), d1=float(d1[k]) if d1 is not None else np.nan))

    def kare_kaydet(deney, g, kd, ek=None):
        for _, r in kd.iterrows():
            satir.append(dict(yontem=yontem, deney=deney, grup=g, birim="kare", ornek_id=f"{yontem}_{r.sequence}_t{int(r.frame):03}",
                              sequence=r.sequence, frame=int(r.frame), gercek=int(r.sequence == "02"), tahmin=int(r.tahmin),
                              n0=r.get("n0", np.nan), n1=r.get("n1", np.nan), ort_d0=r.get("ort_d0", np.nan),
                              ort_d1=r.get("ort_d1", np.nan), gerekce=r.get("gerekce", ""), **(ek or {})))

    # seçim
    ayr, listeler, bayrak = E.cekirdek_secimi(dev)
    kayit["secim"] = {str(k): v for k, v in listeler.items()}
    kayit["bayrak"] = bayrak
    # D01-D07
    for d, sut in E.CEK_DENEY.items():
        s, _ = E.cekirdek_deneyi(dev, gruplar, sut)
        cek_kaydet(d, s)
    # D08-D10
    cek_son = {}
    for d, k in [("D08", 10), ("D09", 5), ("D10", 3)]:
        s, _ = E.cekirdek_deneyi(dev, gruplar, listeler[k])
        cek_son[d] = s
        cek_kaydet(d, s)
    # D11
    s, (esik, yuksek) = E.tek_esik_deneyi(dev, gruplar, listeler[1][0])
    kayit["D11"] = dict(oznitelik=listeler[1][0], esik_z=float(esik), yuksek_deger_sinifi=int(yuksek))
    cek_kaydet("D11", s)
    # D12: D08-D10 kare oyu, doğrulamada seçim
    val_sonuc = {}
    for d in ["D08", "D09", "D10"]:
        tah, d0, d1 = cek_son[d]["val"]
        v = gruplar["val"].assign(tahmin=tah, d0=d0, d1=d1)
        ko = A.kare_oyu(v, kare_listesi["val"])
        val_sonuc[d] = A.metrik((ko.sequence == "02").astype(int), ko.tahmin)["dengeli_dogruluk"]
    sira = {"D08": 10, "D09": 5, "D10": 3}
    secilen = sorted(val_sonuc, key=lambda d: (-val_sonuc[d], sira[d]))[0]
    kayit["D12"] = dict(dogrulama_dengeli=val_sonuc, secilen=secilen, boyut=sira[secilen])
    for g in ["val", "test"]:
        tah, d0, d1 = cek_son[secilen][g]
        ko = A.kare_oyu(gruplar[g].assign(tahmin=tah, d0=d0, d1=d1), kare_listesi[g])
        kare_kaydet("D12", g, ko, {"kaynak": secilen})
    # D13-D14: kare özetleri
    kare = I.kare_ozetleri(cek, sp, yontem)
    kdev = kare[kare.split == "dev"]
    kg = {g: kare[kare.split == g].reset_index(drop=True) for g in ["val", "test"]}
    kayr, k10, sut72, kbayrak = E.kare_secimi(kdev)
    kayit["D14_secim"] = k10
    for d, sut in [("D13", sut72), ("D14", k10)]:
        s, _ = E.kare_deneyi(kdev, kg, sut)
        for g in ["val", "test"]:
            kare_kaydet(d, g, kg[g].assign(tahmin=s[g]))
    # D15 ve D16
    d15_sut = SEKIL_OZ + E.N_DOKU
    s, _ = E.cekirdek_deneyi(dev, gruplar, d15_sut)
    cek_kaydet("D15", s)
    kayit["D15_sabit_nesne"] = {g: int(df.n_sabit.sum()) for g, df in [("dev", dev)] + list(gruplar.items())}
    for g in ["val", "test"]:
        tah, d0, d1 = s[g]
        ko = A.kare_oyu(gruplar[g].assign(tahmin=tah, d0=d0, d1=d1), kare_listesi[g])
        kare_kaydet("D16", g, ko)
    ayr.insert(0, "yontem", yontem); kayr.insert(0, "yontem", yontem)
    return pd.DataFrame(satir), ayr, kayr, kare, kayit


def metrikler(tah):
    satir = []
    for (y, d, g, b), v in tah.groupby(["yontem", "deney", "grup", "birim"]):
        satir.append(dict(yontem=y, deney=d, grup=g, birim=b, **A.metrik(v.gercek, v.tahmin)))
    return pd.DataFrame(satir)
