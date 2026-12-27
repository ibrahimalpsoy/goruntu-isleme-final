# İki yöntemin maskelerinden nesne kaydı, öznitelik tabloları ve kare özetleri
import cv2
import numpy as np
import pandas as pd
from PIL import Image

from .ayarlar import KOK, UNET, SINIF, TUM, DOKU, GLCM_L, GLCM_D
from .veri import oku, yollar
from . import segmentasyon as S
from .oznitelik import cekirdek_oznitelikleri

ETIKET = KOK / "data" / "etiketler"


def ham_maske(yontem, s, f, img=None):
    if yontem == "A":
        return S.a_ham_maske(img if img is not None else oku(yollar(s, f)["ham"]))
    with Image.open(UNET / "binary" / s / f"t{f:03}.png") as im:
        return np.array(im) > 0


def etiketleri_uret(yontem, kareler, ayar=None):
    ETIKET.mkdir(parents=True, exist_ok=True)
    for s, f in kareler:
        img = oku(yollar(s, f)["ham"])
        ham = ham_maske(yontem, s, f, img)
        et = S.son_islem(ham, ayar) if ayar else S.son_islem(ham)
        np.savez_compressed(ETIKET / f"{yontem}_{s}_{f:03}.npz", ham=ham, etiket=et.astype(np.uint16))


def etiket_oku(yontem, s, f):
    z = np.load(ETIKET / f"{yontem}_{s}_{f:03}.npz")
    return z["ham"], z["etiket"].astype(np.int32)


def onisleme_surumu(img, surum):
    """D07 ön işleme kontrolü. 'ham': ham değerler. 'minmaks': karenin kendi min-maks değeriyle [0,1].
    'clahe': minmaks sürümü 255 ile çarpılıp yuvarlanır (uint8), CLAHE (2.0, 8x8), sonra 255'e bölünür."""
    x = img.astype(np.float64)
    if surum == "ham":
        return x, False
    lo, hi = x.min(), x.max()
    sabit = hi == lo
    mm = np.zeros_like(x) if sabit else (x - lo) / (hi - lo)
    if surum == "minmaks":
        return mm, sabit
    u8 = np.round(mm * 255).astype(np.uint8)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8)
    return cl.astype(np.float64) / 255.0, sabit


def oznitelik_tablosu(yontem, split_df, aralik, surum="ham", cekirdek_ici=False, kareler=None, L=GLCM_L, d=GLCM_D):
    satir = []
    tablo = split_df if kareler is None else split_df[[ (s, f) in kareler for s, f in zip(split_df.sequence, split_df.frame)]]
    for r in tablo.itertuples():
        img = oku(yollar(r.sequence, r.frame)["ham"])
        _, et = etiket_oku(yontem, r.sequence, r.frame)
        kenar = S.kenara_degen(et)
        nesneler = [k for k in range(1, et.max() + 1) if k not in kenar and (et == k).any()]
        if surum == "ham":
            x01, ar = None, aralik
        else:
            x01, _ = onisleme_surumu(img, surum)
            ar = (0.0, 1.0)
        for oz in cekirdek_oznitelikleri(img, et, nesneler, ar, L=L, d=d, x01_goruntu=x01, cekirdek_ici=cekirdek_ici):
            oz.update(yontem=yontem, sequence=r.sequence, frame=int(r.frame), split=r.split, label=SINIF[r.sequence],
                      ornek_id=f"{yontem}_{r.sequence}_t{r.frame:03}_n{oz['nesne']}")
            satir.append(oz)
    return pd.DataFrame(satir)


def kare_ozetleri(cek, split_df, yontem):
    """Her karede 24 öznitelik için ortalama, popülasyon standart sapması ve medyan (72 sütun).
    Çekirdeği olmayan kare NA kalır ve 'karar yok' olur."""
    satir = []
    g = {k: v for k, v in cek.groupby(["sequence", "frame"])}
    for r in split_df.itertuples():
        d = dict(yontem=yontem, sequence=r.sequence, frame=int(r.frame), split=r.split, label=SINIF[r.sequence])
        v = g.get((r.sequence, r.frame))
        d["cekirdek_sayisi"] = 0 if v is None else len(v)
        for c in TUM:
            if v is None:
                d[f"{c}_ort"] = d[f"{c}_ss"] = d[f"{c}_med"] = np.nan
            else:
                x = v[c].astype(float)
                d[f"{c}_ort"], d[f"{c}_ss"], d[f"{c}_med"] = x.mean(), x.std(ddof=0), x.median()
        satir.append(d)
    return pd.DataFrame(satir)
