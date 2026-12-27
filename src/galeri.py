# Hata galerisi: birleşmiş, parçalanmış, fazladan, kaçırılmış ve yanlış sınıflandırılmış örnekler (özel teslim)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.segmentation import find_boundaries

from .ayarlar import OZEL
from .veri import oku, yollar
from . import isleme as I


def hata_sayimi(kareler):
    """Tam ve tama yakın anotasyonlu karelerde GT ile tahmin nesnelerinin örtüşmesine göre hata türleri."""
    satir, ornek = [], {}
    for s, f in kareler:
        p = yollar(s, f)
        gt = oku(p["gt"]).astype(np.int32)
        for y in ["A", "B"]:
            _, et = I.etiket_oku(y, s, f)
            g_ids = [k for k in np.unique(gt) if k > 0]
            e_ids = [k for k in np.unique(et) if k > 0]
            birlesik = [e for e in e_ids if len([g for g in np.unique(gt[et == e]) if g > 0 and (gt[et == e] == g).sum() > 0.2 * (gt == g).sum()]) >= 2]
            parcali = [g for g in g_ids if len([e for e in np.unique(et[gt == g]) if e > 0 and (et[gt == g] == e).sum() > 0.2 * (et == e).sum()]) >= 2]
            fazla = [e for e in e_ids if (gt[et == e] > 0).mean() < 0.1]
            kacan = [g for g in g_ids if (et[gt == g] > 0).mean() < 0.1]
            satir.append(dict(yontem=y, sequence=s, frame=f, gt=len(g_ids), tahmin=len(e_ids), birlesmis=len(birlesik),
                              parcalanmis=len(parcali), fazladan=len(fazla), kacirilmis=len(kacan)))
            for tur, liste, kaynak in [("birlesmis", birlesik, "et"), ("parcalanmis", parcali, "gt"), ("fazladan", fazla, "et"), ("kacirilmis", kacan, "gt")]:
                if liste and (y, tur) not in ornek:
                    ornek[(y, tur)] = (s, f, liste[0], kaynak)
    return pd.DataFrame(satir), ornek


def _kirp(img, maske, pay=40):
    yy, xx = np.nonzero(maske)
    r0, r1 = max(0, yy.min() - pay), min(img.shape[0], yy.max() + pay)
    c0, c1 = max(0, xx.min() - pay), min(img.shape[1], xx.max() + pay)
    return r0, r1, c0, c1


def galeri_ciz(ornek, yanlis):
    """ornek: {(yontem, tür): (s, f, id, kaynak)}; yanlis: [(yontem, s, f, nesne, gerçek, tahmin)]"""
    ogeler = list(ornek.items()) + [((y, f"yanlış sınıf ({gs}->{ts})"), (s, f, n, "et")) for y, s, f, n, gs, ts in yanlis]
    n = len(ogeler)
    fig, axes = plt.subplots((n + 3) // 4, 4, figsize=(16, 4.2 * ((n + 3) // 4)))
    for ax, ((y, tur), (s, f, k, kaynak)) in zip(axes.flat, ogeler):
        p = yollar(s, f)
        img = oku(p["ham"]); _, et = I.etiket_oku(y, s, f)
        gt = oku(p["gt"]).astype(np.int32) if p["gt"].exists() else np.zeros_like(et)
        m = (et == k) if kaynak == "et" else (gt == k)
        r0, r1, c0, c1 = _kirp(img, m)
        ax.imshow(img[r0:r1, c0:c1], cmap="gray", vmin=0, vmax=np.percentile(img, 99.7))
        gb = find_boundaries(gt[r0:r1, c0:c1]); eb = find_boundaries(et[r0:r1, c0:c1])
        ov = np.zeros(gb.shape + (4,)); ov[gb] = [0, 1, 0, 0.9]; ov[eb] = [1, 0.2, 0.2, 0.9]
        ax.imshow(ov)
        ax.set_title(f"{y}: {tur}\n{s}/t{f:03}", fontsize=10); ax.axis("off")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle("Yeşil: GT sınırı, kırmızı: yöntemin nesne sınırı", y=1.0)
    fig.tight_layout()
    fig.savefig(OZEL / "hata_galerisi.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
