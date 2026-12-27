# Öznitelik seçimi, en yakın merkez kuralları, D01-D16 deneyleri ve metrikler
import numpy as np
import pandas as pd

from .ayarlar import EPS_FISHER, KORELASYON_ESIGI, BOYUTLAR


# ---------------- Temizleme ve seçim (yalnız geliştirme verisiyle) ----------------
def temizle_ve_doldur(dev, digerleri, sutunlar):
    """Sonsuz değerler eksik sayılır. Geliştirmede tamamen eksik veya sabit sütunlar işaretlenir.
    Kalan eksikler geliştirme medyanıyla (sınıftan bağımsız) doldurulur."""
    dev = dev[sutunlar].replace([np.inf, -np.inf], np.nan)
    bayrak = {}
    for c in sutunlar:
        v = dev[c]
        if v.isna().all():
            bayrak[c] = "tamamen_eksik"
        elif v.nunique(dropna=True) <= 1:
            bayrak[c] = "sabit"
    medyan = dev.median()
    eksik_sayisi = dev.isna().sum().to_dict()
    dev = dev.fillna(medyan)
    cikti = [d[sutunlar].replace([np.inf, -np.inf], np.nan).fillna(medyan) for d in digerleri]
    return dev, cikti, bayrak, medyan, eksik_sayisi


def ayrisma(X, y, sutunlar):
    satir = []
    for c in sutunlar:
        a, b = X.loc[y == 0, c], X.loc[y == 1, c]
        m0, m1, s0, s1 = a.mean(), b.mean(), a.std(ddof=1), b.std(ddof=1)
        n0, n1 = len(a), len(b)
        sp = np.sqrt(((n0 - 1) * s0 ** 2 + (n1 - 1) * s1 ** 2) / (n0 + n1 - 2))
        satir.append(dict(oznitelik=c, n0=n0, n1=n1, ort0=m0, ss0=s0, med0=a.median(), ort1=m1, ss1=s1, med1=b.median(),
                          fisher=(m1 - m0) ** 2 / (s1 ** 2 + s0 ** 2 + EPS_FISHER),
                          cohen_d=(m1 - m0) / sp if sp > 0 else np.nan))
    return pd.DataFrame(satir)


def sec(X, ayr, bayrak, boyutlar=BOYUTLAR):
    """Fisher puanına göre azalan sırada ilerler. Seçilmiş bir sütunla |Spearman| >= 0,90 olan sütun sona ertelenir.
    İstenen boyuta ulaşılamazsa ertelenenler puan sırasıyla geri eklenir ve işaretlenir."""
    aday = ayr[~ayr.oznitelik.isin(bayrak)].sort_values("fisher", ascending=False).oznitelik.tolist()
    rho = X[aday].corr(method="spearman").abs()
    secilen, ertelenen = [], []
    for c in aday:
        if any(rho.loc[c, s] >= KORELASYON_ESIGI for s in secilen):
            ertelenen.append(c)
        else:
            secilen.append(c)
    sira = secilen + ertelenen
    listeler = {k: sira[:k] for k in boyutlar}
    durum = {c: ("secildi" if c in secilen else "ertelendi") for c in aday}
    return listeler, sira, durum, ertelenen


def olcekleyici(dev):
    ort = dev.mean()
    ss = dev.std(ddof=0).replace(0, 1.0)
    return lambda d: (d - ort) / ss


# ---------------- Karar kuralları ----------------
def merkezler(Z, y):
    return Z[y == 0].mean().values, Z[y == 1].mean().values


def en_yakin_merkez(Z, m0, m1):
    d0 = np.sqrt(((Z.values - m0) ** 2).sum(1))
    d1 = np.sqrt(((Z.values - m1) ** 2).sum(1))
    tah = np.where(d1 < d0, 1, 0)          # eşitlikte sınıf 0
    return tah, d0, d1


def tek_esik(z, y_dev, z_dev):
    m0, m1 = z_dev[y_dev == 0].mean(), z_dev[y_dev == 1].mean()
    esik = (m0 + m1) / 2
    yuksek = 1 if m1 > m0 else 0
    return np.where(z > esik, yuksek, 1 - yuksek), esik, yuksek


def kare_oyu(df_cek, kare_listesi):
    """df_cek: sequence, frame, tahmin, d0, d1. Çoğunluk oyu, eşitlikte ortalama merkez uzaklığı, o da eşitse 0.
    Hiç çekirdeği olmayan kare 'karar yok' (-1)."""
    g = {k: v for k, v in df_cek.groupby(["sequence", "frame"])}
    satir = []
    for s, f in kare_listesi:
        if (s, f) not in g:
            satir.append(dict(sequence=s, frame=f, n0=0, n1=0, ort_d0=np.nan, ort_d1=np.nan, tahmin=-1, gerekce="karar yok"))
            continue
        v = g[(s, f)]
        n1 = int((v.tahmin == 1).sum()); n0 = int((v.tahmin == 0).sum())
        a0, a1 = v.d0.mean(), v.d1.mean()
        if n0 != n1:
            t, ger = int(n1 > n0), "çoğunluk"
        elif a0 != a1:
            t, ger = int(a1 < a0), "eşit oy, ortalama uzaklık"
        else:
            t, ger = 0, "ikinci eşitlik, sınıf 0"
        satir.append(dict(sequence=s, frame=f, n0=n0, n1=n1, ort_d0=a0, ort_d1=a1, tahmin=t, gerekce=ger))
    return pd.DataFrame(satir)


# ---------------- Metrikler ----------------
def metrik(y, p):
    """Sınıf 1 pozitif. p = -1 'karar yok': doğrulukta hata, kendi sınıfının duyarlılığında kaçırılmış sayılır."""
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    if n == 0:
        return dict(n0=0, n1=0, dogruluk=np.nan, dengeli_dogruluk=np.nan, kesinlik=np.nan, duyarlilik=np.nan, f1=np.nan, kapsam=np.nan)
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    r1 = tp / n1 if n1 else np.nan
    r0 = tn / n0 if n0 else np.nan
    kes = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * kes * r1 / (kes + r1) if (not np.isnan(kes) and not np.isnan(r1) and kes + r1 > 0) else (0.0 if tp == 0 and n1 else np.nan)
    return dict(n0=n0, n1=n1, dogruluk=float((p == y).mean()), dengeli_dogruluk=np.nanmean([r0, r1]) if n0 and n1 else np.nan,
                kesinlik=kes, duyarlilik=r1, ozgulluk=r0, f1=f1, kapsam=float((p >= 0).mean()),
                tp=tp, fp=fp, tn=tn, fn=n1 - tp, karar_yok=int((p < 0).sum()))
