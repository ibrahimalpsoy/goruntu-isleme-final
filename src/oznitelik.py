# Her çekirdek için 24 öznitelik: 8 birinci derece yoğunluk, 8 şekil, 8 GLCM dokusu
import numpy as np
from scipy.stats import skew, kurtosis
from skimage.measure import regionprops

from .ayarlar import BIRINCI, SEKIL_OZ, DOKU, ENTROPI_KUTU

# GLCM yön ofsetleri (satır, sütun): 0, 45, 90, 135 derece
def ofsetler(d):
    return {0: (0, d), 45: (-d, d), 90: (-d, 0), 135: (-d, -d)}


def birinci_derece(deger, aralik):
    """deger: maske içindeki ham pikseller (float). aralik: (alt, ust) histogram aralığı."""
    v = np.clip(deger.astype(np.float64), aralik[0], aralik[1])
    n = v.size
    hist, _ = np.histogram(v, bins=ENTROPI_KUTU, range=aralik)
    p = hist[hist > 0] / n
    return dict(ortalama=v.mean(), medyan=np.median(v), std=v.std(ddof=0), min=v.min(), maks=v.max(),
                carpiklik=skew(v, bias=False) if n > 2 and v.std() > 0 else np.nan,
                basiklik=kurtosis(v, fisher=True, bias=False) if n > 3 and v.std() > 0 else np.nan,
                entropi=float(-(p * np.log2(p)).sum()))


def sekil(bolge):
    alan = float(bolge.area)
    cevre = float(bolge.perimeter)
    buyuk, kucuk = float(bolge.axis_major_length), float(bolge.axis_minor_length)
    return dict(alan=alan, cevre=cevre, dairesellik=4 * np.pi * alan / cevre ** 2 if cevre > 0 else np.nan,
                dis_merkezlik=float(bolge.eccentricity), doluluk=float(bolge.solidity),
                buyuk_eksen=buyuk, kucuk_eksen=kucuk, eksen_orani=buyuk / kucuk if kucuk > 0 else np.nan)


def kuantala(x01, L):
    return np.minimum(L - 1, np.floor(L * x01)).astype(np.int64)


def glcm_ozellik(q, maske, L, d):
    """Sadece iki ucu da maske içindeki piksel çiftleri. Her yönde simetrik, toplamı 1 olan matris.
    Dört yönün geçerli olanlarının ölçüleri eşit ağırlıkla ortalanır. Geçerli çift yoksa NA."""
    H, W = maske.shape
    yon = []
    for a, (dy, dx) in ofsetler(d).items():
        y0, y1 = max(0, -dy), min(H, H - dy)
        x0, x1 = max(0, -dx), min(W, W - dx)
        m1 = maske[y0:y1, x0:x1]
        m2 = maske[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        cift = m1 & m2
        if not cift.any():
            continue
        i = q[y0:y1, x0:x1][cift]
        j = q[y0 + dy:y1 + dy, x0 + dx:x1 + dx][cift]
        P = np.bincount(i * L + j, minlength=L * L).reshape(L, L).astype(np.float64)
        P = P + P.T
        P /= P.sum()
        I, J = np.indices((L, L))
        mi = (I * P).sum(); mj = (J * P).sum()
        si = np.sqrt(((I - mi) ** 2 * P).sum()); sj = np.sqrt(((J - mj) ** 2 * P).sum())
        nz = P[P > 0]
        asm = (P ** 2).sum()
        yon.append(dict(kontrast=((I - J) ** 2 * P).sum(), farklilik=(np.abs(I - J) * P).sum(),
                        homojenlik=(P / (1 + (I - J) ** 2)).sum(), enerji=np.sqrt(asm), asm=asm,
                        korelasyon=((I - mi) * (J - mj) * P).sum() / (si * sj) if si > 0 and sj > 0 else np.nan,
                        ortak_entropi=float(-(nz * np.log2(nz)).sum()), en_yuksek_olasilik=P.max()))
    if not yon:
        return {k: np.nan for k in DOKU}, 0
    return {k: np.nanmean([y[k] for y in yon]) if not all(np.isnan(y[k]) for y in yon) else np.nan for k in DOKU}, len(yon)


def cekirdek_oznitelikleri(img, etiket, nesne_listesi, aralik, L=32, d=1, x01_goruntu=None, cekirdek_ici=False):
    """img: ham kare (float'a çevrilir). aralik: histogram ve GLCM için ortak (alt, ust).
    x01_goruntu verilirse doku ve yoğunluk o görüntüden hesaplanır (D07 ön işleme sürümleri için).
    cekirdek_ici=True: D15, her çekirdeğin kendi min-maks değeriyle normalize edilmiş doku."""
    kaynak = img.astype(np.float64) if x01_goruntu is None else x01_goruntu.astype(np.float64)
    satirlar = []
    bolgeler = {b.label: b for b in regionprops(etiket)}
    for k in nesne_listesi:
        b = bolgeler[k]
        r0, c0, r1, c1 = b.bbox
        m = b.image                                  # kutu içindeki ikili maske
        parca = kaynak[r0:r1, c0:c1]
        deger = parca[m]
        oz = {}
        oz.update(birinci_derece(deger, aralik))
        oz.update(sekil(b))
        if cekirdek_ici:
            lo, hi = deger.min(), deger.max()
            oz["cekirdek_min"], oz["cekirdek_maks"] = lo, hi
            if hi == lo:
                doku, gecerli = {kk: np.nan for kk in DOKU}, 0
            else:
                x = (parca - lo) / (hi - lo)
                doku, gecerli = glcm_ozellik(kuantala(np.clip(x, 0, 1), L), m, L, d)
        else:
            x = (np.clip(parca, aralik[0], aralik[1]) - aralik[0]) / (aralik[1] - aralik[0])
            doku, gecerli = glcm_ozellik(kuantala(x, L), m, L, d)
        oz.update(doku)
        oz["gecerli_yon"] = gecerli
        oz["nesne"] = int(k)
        oz["kutu"] = f"{r0},{c0},{r1},{c1}"
        satirlar.append(oz)
    return satirlar
