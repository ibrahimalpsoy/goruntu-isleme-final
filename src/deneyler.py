# D01-D16: bir yöntemin öznitelik tablolarından tahminler ve metrikler
import numpy as np
import pandas as pd

from .ayarlar import BIRINCI, SEKIL_OZ, DOKU, TUM
from . import analiz as A

CEK_DENEY = {"D01": BIRINCI, "D02": SEKIL_OZ, "D03": DOKU, "D04": BIRINCI + SEKIL_OZ, "D05": BIRINCI + DOKU,
             "D06": SEKIL_OZ + DOKU, "D07": TUM}
N_DOKU = [f"n_{c}" for c in DOKU]          # D15: çekirdek içi normalize doku


def _hazirla(dev, digerleri, sutunlar):
    dv, dg, bayrak, medyan, eksik = A.temizle_ve_doldur(dev, digerleri, sutunlar)
    kullan = [c for c in sutunlar if c not in bayrak]
    olc = A.olcekleyici(dv[kullan])
    return olc(dv[kullan]), [olc(d[kullan]) for d in dg], kullan, bayrak, eksik


def cekirdek_secimi(dev):
    dv, _, bayrak, _, eksik = A.temizle_ve_doldur(dev, [], TUM)
    y = dev.label.values
    ayr = A.ayrisma(dv, y, [c for c in TUM if c not in bayrak])
    listeler, sira, durum, ertelenen = A.sec(dv, ayr, bayrak)
    ayr["sira"] = ayr.oznitelik.map({c: i + 1 for i, c in enumerate(sira)})
    ayr["durum"] = ayr.oznitelik.map(durum)
    ayr["gecerli_n"] = ayr.oznitelik.map(lambda c: int(dev[c].replace([np.inf, -np.inf], np.nan).notna().sum()))
    ayr["eksik_doldurulan"] = ayr.oznitelik.map(eksik)
    for k, v in listeler.items():
        ayr[f"ilk{k}"] = ayr.oznitelik.isin(v)
    return ayr, listeler, bayrak


def cekirdek_deneyi(dev, gruplar, sutunlar):
    """En yakın merkez. gruplar: {'val': df, 'test': df}. Dönüş: {grup: (tahmin, d0, d1)}"""
    Zd, Zg, kullan, bayrak, _ = _hazirla(dev, list(gruplar.values()), sutunlar)
    m0, m1 = A.merkezler(Zd, dev.label.values)
    return {g: A.en_yakin_merkez(z, m0, m1) for g, z in zip(gruplar, Zg)}, kullan


def tek_esik_deneyi(dev, gruplar, sutun):
    Zd, Zg, _, _, _ = _hazirla(dev, list(gruplar.values()), [sutun])
    out = {}
    for g, z in zip(gruplar, Zg):
        tah, esik, yuksek = A.tek_esik(z[sutun].values, dev.label.values, Zd[sutun].values)
        out[g] = (tah, np.abs(z[sutun].values - esik), None)
    return out, (esik, yuksek)


def kare_secimi(kdev):
    sut = [f"{c}_{s}" for c in TUM for s in ("ort", "ss", "med")]
    kd = kdev[kdev.cekirdek_sayisi > 0]
    dv, _, bayrak, _, eksik = A.temizle_ve_doldur(kd, [], sut)
    ayr = A.ayrisma(dv, kd.label.values, [c for c in sut if c not in bayrak])
    listeler, sira, durum, _ = A.sec(dv, ayr, bayrak, boyutlar=[10])
    ayr["sira"] = ayr.oznitelik.map({c: i + 1 for i, c in enumerate(sira)})
    ayr["durum"] = ayr.oznitelik.map(durum)
    ayr["ilk10"] = ayr.oznitelik.isin(listeler[10])
    return ayr, listeler[10], sut, bayrak


def kare_deneyi(kdev, kgruplar, sutunlar):
    kd = kdev[kdev.cekirdek_sayisi > 0]
    gecerli = {g: k[k.cekirdek_sayisi > 0] for g, k in kgruplar.items()}
    Zd, Zg, kullan, _, _ = _hazirla(kd, list(gecerli.values()), sutunlar)
    m0, m1 = A.merkezler(Zd, kd.label.values)
    out = {}
    for (g, k), z in zip(kgruplar.items(), Zg):
        tah, d0, d1 = A.en_yakin_merkez(z, m0, m1)
        t = pd.Series(-1, index=k.index); t.loc[gecerli[g].index] = tah
        out[g] = t.values
    return out, kullan
