# Segmentasyon değerlendirmesi, GLCM ayar deneyi, ön işleme ve sınır hatası kontrolleri, bonus deneyler
import json
import time

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import disk

from .ayarlar import SONUC, SEED, TUM, DOKU, SEKIL_OZ, BIRINCI, UNET
from .veri import oku, yollar
from . import segmentasyon as S, isleme as I, degerlendirme as V, deneyler as E, analiz as A
from .oznitelik import cekirdek_oznitelikleri


# ---------------- Aşama 1: segmentasyon ve sayım ----------------
def segmentasyon_tablosu(split_df, kapsam_df, unet_model=None, lohi=None, gruplar=("dev", "val", "test")):
    """Her yöntem ve kare için: ST ve GT piksel ölçütleri (son işlem öncesi ve sonrası), sayım hatası, süre."""
    kap = {(r.sequence, r.frame): r.kapsam for r in kapsam_df.itertuples()}
    satir = []
    for r in split_df[split_df.split.isin(gruplar)].itertuples():
        p = yollar(r.sequence, r.frame)
        img = oku(p["ham"]); st = oku(p["st"]) > 0; tra = oku(p["tra"])
        gt = oku(p["gt"]) if p["gt"].exists() else None
        for y in ["A", "B"]:
            ham, et = I.etiket_oku(y, r.sequence, r.frame)
            son = et > 0
            # süre: ön işleme + tahmin + son işlem (eğitim hariç)
            t0 = time.perf_counter()
            if y == "A":
                m = S.a_ham_maske(img)
            else:
                m = S.unet_tahmin(unet_model, img, *lohi)
            S.son_islem(m)
            ms = (time.perf_counter() - t0) * 1000
            d = dict(yontem=y, sequence=r.sequence, frame=int(r.frame), split=r.split, ms_kare=ms,
                     referans_sayi=int(len(np.unique(tra)) - 1), tahmin_sayi=int(et.max()))
            d["sayim_hatasi"] = d["tahmin_sayi"] - d["referans_sayi"]
            for ad, mm in [("once", ham), ("sonra", son)]:
                for k, v in V.piksel(mm, st).items():
                    d[f"st_{ad}_{k}"] = v
            if gt is not None:
                gk = kap[(r.sequence, r.frame)]
                d["gt_kapsam"] = gk
                for ad, mm in [("once", ham), ("sonra", son)]:
                    bolge = None if gk == "tam" else V.gt_bolgesi(gt, tra, mm)
                    for k, v in V.piksel(mm, gt > 0, bolge).items():
                        d[f"gt_{ad}_{k}"] = v
            satir.append(d)
    return pd.DataFrame(satir)


def segmentasyon_ozeti(seg, gruplar=("val", "test")):
    satir = []
    for (y, g, s), v in seg[seg.split.isin(gruplar)].groupby(["yontem", "split", "sequence"]):
        d = dict(yontem=y, grup=g, sekans=s, kare_sayim=len(v), **{f"sayim_{k}": x for k, x in V.sayim_ozeti(v.sayim_hatasi).items() if k != "n"},
                 ms_kare=v.ms_kare.mean())
        for ref in ["st", "gt"]:
            w = v[v[f"{ref}_sonra_dice"].notna()] if f"{ref}_sonra_dice" in v else v.iloc[:0]
            d[f"{ref}_kare"] = len(w)
            for k in ["dice", "iou", "kesinlik", "duyarlilik"]:
                d[f"{ref}_{k}"] = w[f"{ref}_sonra_{k}"].mean() if len(w) else np.nan
                d[f"{ref}_once_{k}"] = w[f"{ref}_once_{k}"].mean() if len(w) else np.nan
        satir.append(d)
    return pd.DataFrame(satir)


# ---------------- GLCM ayar deneyi ----------------
def glcm_deneyi(split_df, aralik, n_kare=4):
    rng = np.random.default_rng(SEED)
    dev = split_df[split_df.split == "dev"]
    kareler = []
    for s in ["01", "02"]:
        fr = sorted(dev[dev.sequence == s].frame)
        kareler += [(s, int(f)) for f in rng.choice(fr, n_kare, replace=False)]
    satir = []
    for y in ["A", "B"]:
        for L in [16, 32]:
            for dd in [1, 2]:
                t = I.oznitelik_tablosu(y, split_df, aralik, kareler=kareler, L=L, d=dd)
                tam = t[DOKU].notna().all(axis=1)
                for s, v in t.groupby("sequence"):
                    satir.append(dict(yontem=y, L=L, d=dd, sekans=s, nesne=len(v), kullanilabilir=int(tam[v.index].sum()),
                                      kontrast_ort=v.kontrast.mean(), kontrast_ss=v.kontrast.std(),
                                      homojenlik_ort=v.homojenlik.mean(), homojenlik_ss=v.homojenlik.std(),
                                      korelasyon_na=int(v.korelasyon.isna().sum())))
    return pd.DataFrame(satir), kareler


# ---------------- Ön işleme kontrolü (D07) ----------------
def onisleme_kontrolu(yontem, split_df, aralik, cek_ham):
    sp = split_df[split_df.split != "tampon"]
    satir, tablolar = [], {"ham": cek_ham}
    for surum in ["minmaks", "clahe"]:
        tablolar[surum] = I.oznitelik_tablosu(yontem, sp, aralik, surum=surum)
    for surum, cek in tablolar.items():
        dev = cek[cek.split == "dev"]
        gr = {g: cek[cek.split == g] for g in ["val", "test"]}
        s, _ = E.cekirdek_deneyi(dev, gr, TUM)
        for g, (tah, d0, d1) in s.items():
            satir.append(dict(yontem=yontem, surum=surum, grup=g, **A.metrik(gr[g].label.values, tah)))
    return pd.DataFrame(satir), tablolar


# ---------------- Sınır hatası kontrolü ----------------
SINIR_OZ = ["alan", "cevre", "dairesellik", "ortalama", "kontrast", "entropi"]


def sinir_kontrolu(split_df, kapsam_df, aralik):
    """GT bulunan karelerde A ve B nesnelerini aynı GT çekirdeğiyle eşleştirip (IoU >= 0,50, bire bir)
    ikisinin de eşleştiği nesnelerde seçili ölçülerin GT'ye göre mutlak farkı."""
    satir, eslesme = [], []
    gt_kareler = kapsam_df[kapsam_df.split.isin(["dev", "val", "test"])]
    for r in gt_kareler.itertuples():
        p = yollar(r.sequence, r.frame)
        img = oku(p["ham"]); gt = oku(p["gt"]).astype(np.int32)
        gt_ids = [k for k in np.unique(gt) if k > 0]
        gt_oz = {o["nesne"]: o for o in cekirdek_oznitelikleri(img, gt, gt_ids, aralik)}
        es = {}
        for y in ["A", "B"]:
            _, et = I.etiket_oku(y, r.sequence, r.frame)
            ciftler = V.iou_eslestir(gt, et)
            es[y] = {a: b for a, b, _ in ciftler}
            eslesme.append(dict(yontem=y, sequence=r.sequence, frame=r.frame, split=r.split, gt_nesne=len(gt_ids),
                                eslesen=len(ciftler), eslesmeyen_gt=len(gt_ids) - len(ciftler)))
            es[y + "_oz"] = {o["nesne"]: o for o in cekirdek_oznitelikleri(img, et, list(es[y].values()), aralik)}
        ortak = set(es["A"]) & set(es["B"])
        for g in ortak:
            d = dict(sequence=r.sequence, frame=r.frame, split=r.split, gt_id=int(g), a_id=es["A"][g], b_id=es["B"][g])
            for y in ["A", "B"]:
                o = es[y + "_oz"][es[y][g]]
                for c in SINIR_OZ:
                    d[f"{y}_{c}_fark"] = abs(o[c] - gt_oz[g][c])
            satir.append(d)
    return pd.DataFrame(satir), pd.DataFrame(eslesme)


# ---------------- Vize ayarı ile yeni ayarın karşılaştırılması (doğrulama) ----------------
def vize_karsilastirma(split_df):
    satir = []
    for r in split_df[split_df.split == "val"].itertuples():
        p = yollar(r.sequence, r.frame)
        img = oku(p["ham"]); st = oku(p["st"]) > 0; ref = int(len(np.unique(oku(p["tra"]))) - 1)
        v = S.vize_pipeline(img)
        _, yeni = I.etiket_oku("A", r.sequence, r.frame)
        for ad, et in [("vize", v), ("final", yeni)]:
            d = dict(ayar=ad, sequence=r.sequence, frame=int(r.frame), sayim_hatasi=int(et.max()) - ref)
            d.update({f"st_{k}": x for k, x in V.piksel(et > 0, st).items() if k in ("dice", "iou")})
            satir.append(d)
    return pd.DataFrame(satir)


def temizlik_kaybi(split_df):
    """Son işlem öncesi maskede bulunup temizlikten sonra kaybolan TRA işaretleri (gerçek çekirdek kaybı)."""
    satir = []
    for r in split_df[split_df.split != "tampon"].itertuples():
        tra = oku(yollar(r.sequence, r.frame)["tra"])
        ids = [k for k in np.unique(tra) if k > 0]
        for y in ["A", "B"]:
            ham, et = I.etiket_oku(y, r.sequence, r.frame)
            once = sum(1 for k in ids if ham[tra == k].mean() >= 0.5)
            sonra = sum(1 for k in ids if (et[tra == k] > 0).mean() >= 0.5)
            satir.append(dict(yontem=y, sequence=r.sequence, frame=int(r.frame), split=r.split, isaret=len(ids),
                              once_kapsanan=once, sonra_kapsanan=sonra, kaybolan=once - sonra))
    return pd.DataFrame(satir)
