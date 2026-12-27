# Veri envanteri, zaman blokları, anotasyon kapsamı ve iz kesişimleri
import numpy as np
import pandas as pd
from PIL import Image

from .ayarlar import VERI, KOK, SEKANSLAR, KARE_SAYISI, SINIF, SEED, grup


def yollar(s, i):
    return dict(ham=VERI / s / f"t{i:03}.tif", st=VERI / f"{s}_ST" / "SEG" / f"man_seg{i:03}.tif",
                gt=VERI / f"{s}_GT" / "SEG" / f"man_seg{i:03}.tif", tra=VERI / f"{s}_GT" / "TRA" / f"man_track{i:03}.tif")


def oku(yol):
    with Image.open(yol) as im:
        return np.array(im)


def envanter():
    """Her kare için boyut, tip, yoğunluk aralığı ve hangi referans dosyalarının bulunduğu."""
    vize = pd.read_csv(KOK / "data" / "vize_kareleri.csv", dtype={"sekans": str})
    vize_k = {(r.sekans.zfill(2), int(r.kare)): r.grup for r in vize.itertuples()}
    satir = []
    for s in SEKANSLAR:
        assert len(list((VERI / s).glob("t*.tif"))) == KARE_SAYISI
        for i in range(KARE_SAYISI):
            p = yollar(s, i)
            x = oku(p["ham"])
            tra = oku(p["tra"]) if p["tra"].exists() else None
            satir.append(dict(sequence=s, frame=i, label=SINIF[s], split=grup(i), buffer=int(grup(i) == "tampon"),
                              height=x.shape[0], width=x.shape[1], dtype=str(x.dtype), min=int(x.min()), max=int(x.max()),
                              gt=int(p["gt"].exists()), st=int(p["st"].exists()), tra=int(tra is not None),
                              tra_count=int(len(np.unique(tra)) - 1) if tra is not None else -1,
                              vize_grubu=vize_k.get((s, i), ""), seed=SEED))
    return pd.DataFrame(satir)


def gt_kapsami(df):
    """GT/SEG dosyası olan karelerde, TRA işaretlerinin kaçının bir GT nesnesiyle örtüştüğü.
    Bütün işaretler örtüşüyorsa tam kare, değilse kısmi anotasyon sayıyorum."""
    satir = []
    for r in df[df["gt"] == 1].itertuples():
        p = yollar(r.sequence, r.frame)
        gt, tra = oku(p["gt"]), oku(p["tra"])
        idler = [k for k in np.unique(tra) if k > 0]
        kapsanan = sum(1 for k in idler if (gt[tra == k] > 0).mean() >= 0.5)
        satir.append(dict(sequence=r.sequence, frame=r.frame, split=r.split, gt_nesne=int(len(np.unique(gt)) - 1),
                          tra_isaret=len(idler), kapsanan_isaret=kapsanan,
                          kapsam="tam" if kapsanan == len(idler) else "kismi"))
    return pd.DataFrame(satir)


def iz_kesisimleri(df):
    """Her sekansta TRA kimliklerinin bloklar arasında ortak olanları."""
    satir = []
    for s in SEKANSLAR:
        kim = {}
        for g in ["dev", "val", "test"]:
            ids = set()
            for i in df[(df.sequence == s) & (df.split == g)].frame:
                t = oku(yollar(s, i)["tra"])
                ids |= set(int(k) for k in np.unique(t) if k > 0)
            kim[g] = ids
        for a, b in [("dev", "val"), ("dev", "test"), ("val", "test")]:
            ortak = kim[a] & kim[b]
            satir.append(dict(sequence=s, grup1=a, grup2=b, iz1=len(kim[a]), iz2=len(kim[b]), ortak=len(ortak),
                              grup2_orani=len(ortak) / max(1, len(kim[b]))))
    return pd.DataFrame(satir), None
