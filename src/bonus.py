# İsteğe bağlı deneyler: B2 (aynı çekirdekler), B3 (arka plan), B4 (tekrarlayan izler)
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import disk

from .ayarlar import BIRINCI
from .veri import oku, yollar
from . import isleme as I, analiz as A
from .oznitelik import birinci_derece


def b2_ayni_cekirdekler(tah, sinir_df):
    """Test grubunda A ve B'nin aynı GT çekirdeğine eşleşen nesneleri. D07 tahminleri yeniden hesaplanmadan süzülür."""
    t = tah[(tah.deney == "D07") & (tah.grup == "test")]
    ta = t[t.yontem == "A"].set_index(["sequence", "frame", "nesne"])
    tb = t[t.yontem == "B"].set_index(["sequence", "frame", "nesne"])
    satir = []
    for r in sinir_df[sinir_df.split == "test"].itertuples():
        ka, kb = (r.sequence, r.frame, r.a_id), (r.sequence, r.frame, r.b_id)
        if ka in ta.index and kb in tb.index:
            satir.append(dict(sequence=r.sequence, frame=r.frame, gt_id=r.gt_id, gercek=int(ta.loc[ka].gercek),
                              a_tahmin=int(ta.loc[ka].tahmin), b_tahmin=int(tb.loc[kb].tahmin)))
    return pd.DataFrame(satir)


def b3_arka_plan(split_df, cek_a, cek_b):
    """Üç girdi: (1) tüm karenin ortalaması, (2) arka planın 8 yoğunluk özelliği, (3) çekirdek ortalamalarının kare içi ortalaması.
    Arka plan: A ve B maskelerinin birleşimi 3 piksellik diskle genişletilip tersi alınır."""
    sp = split_df[split_df.split != "tampon"]
    satir = []
    for r in sp.itertuples():
        img = oku(yollar(r.sequence, r.frame)["ham"]).astype(float)
        _, ea = I.etiket_oku("A", r.sequence, r.frame)
        _, eb = I.etiket_oku("B", r.sequence, r.frame)
        arka = ~ndi.binary_dilation((ea > 0) | (eb > 0), structure=disk(3))
        d = dict(sequence=r.sequence, frame=int(r.frame), split=r.split, label=int(r.sequence == "02"), kare_ort=img.mean())
        d.update({f"arka_{k}": v for k, v in birinci_derece(img[arka], (0, 255)).items()})
        satir.append(d)
    df = pd.DataFrame(satir)
    for y, c in [("A", cek_a), ("B", cek_b)]:
        m = c.groupby(["sequence", "frame"]).ortalama.mean().rename(f"cek_ort_{y}")
        df = df.merge(m, left_on=["sequence", "frame"], right_index=True, how="left")
    return df


def b3_siniflandir(df, sutunlar):
    sonuc = {}
    dev = df[df.split == "dev"].dropna(subset=sutunlar)
    olc = A.olcekleyici(dev[sutunlar])
    m0, m1 = A.merkezler(olc(dev[sutunlar]), dev.label.values)
    for g in ["val", "test"]:
        v = df[df.split == g]
        tah = np.full(len(v), -1)
        ok = v[sutunlar].notna().all(axis=1).values
        if ok.any():
            tah[ok] = A.en_yakin_merkez(olc(v.loc[ok, sutunlar]), m0, m1)[0]
        sonuc[g] = A.metrik(v.label.values, tah)
    return sonuc


def b4_izler(split_df, tah):
    """TRA işaretlerini her sekans içinde en çok örtüştükleri tahmin nesnesiyle bire bir eşleştirir.
    Testteki izlerin ne kadarının geliştirmede de görüldüğünü ve D07'nin ortak izler çıkarıldıktan sonraki başarısını verir."""
    sp = split_df[split_df.split != "tampon"]
    es, dev_iz = [], {"01": set(), "02": set()}
    for r in sp.itertuples():
        tra = oku(yollar(r.sequence, r.frame)["tra"]).astype(np.int64)
        if r.split == "dev":
            dev_iz[r.sequence] |= set(int(k) for k in np.unique(tra) if k > 0)
        for y in ["A", "B"]:
            _, et = I.etiket_oku(y, r.sequence, r.frame)
            ciftler = []
            for k in np.unique(tra):
                if k == 0:
                    continue
                o = et[tra == k]
                o = o[o > 0]
                if len(o):
                    v, c = np.unique(o, return_counts=True)
                    for vv, cc in zip(v, c):
                        ciftler.append((cc, int(k), int(vv)))
            ciftler.sort(reverse=True)
            ka, kb = set(), set()
            for cc, k, vv in ciftler:
                if k in ka or vv in kb:
                    continue
                ka.add(k); kb.add(vv)
                es.append(dict(yontem=y, sequence=r.sequence, frame=int(r.frame), split=r.split, iz=k, nesne=vv))
            for k in set(int(x) for x in np.unique(tra) if x > 0) - ka:
                es.append(dict(yontem=y, sequence=r.sequence, frame=int(r.frame), split=r.split, iz=k, nesne=-1))
    es = pd.DataFrame(es)
    es["devde_var"] = [iz in dev_iz[s] for s, iz in zip(es.sequence, es.iz)]
    t = tah[(tah.deney == "D07") & (tah.grup == "test")][["yontem", "sequence", "frame", "nesne", "gercek", "tahmin"]]
    m = es[(es.split == "test") & (es.nesne > 0)].merge(t, on=["yontem", "sequence", "frame", "nesne"], how="inner")
    return es, m
