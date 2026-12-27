# Piksel ve sayım ölçütleri. GT kısmi ise sadece anotasyon kapsamı doğrulanmış bölgede değerlendirilir.
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.morphology import disk


def piksel(tah, ref, bolge=None):
    if bolge is not None:
        tah, ref = tah[bolge], ref[bolge]
    tp = int((tah & ref).sum()); fp = int((tah & ~ref).sum()); fn = int((~tah & ref).sum())
    na = lambda a, b: a / b if b else np.nan
    return dict(tp=tp, fp=fp, fn=fn, dice=na(2 * tp, 2 * tp + fp + fn), iou=na(tp, tp + fp + fn),
                kesinlik=na(tp, tp + fp), duyarlilik=na(tp, tp + fn))


def gt_bolgesi(gt, tra, tah_maske, yaricap=10):
    """Kısmi anotasyonda değerlendirme bölgesi: anotasyonlu GT nesnelerinin 10 piksel genişletilmiş birleşimi.
    Bu bölgeye taşan ve anotasyonsuz bir çekirdeğin TRA işaretini içeren tahmin bileşenleri dışarıda bırakılır,
    böylece eksik GT etiketleri arka plan sayılmaz."""
    bolge = ndi.binary_dilation(gt > 0, structure=disk(yaricap))
    anotasyonsuz = [k for k in np.unique(tra) if k > 0 and (gt[tra == k] > 0).mean() < 0.5]
    if anotasyonsuz:
        bil = label(tah_maske, connectivity=2)
        isaretli = np.isin(tra, anotasyonsuz)
        disla = np.unique(bil[isaretli & (bil > 0)])
        bolge &= ~np.isin(bil, disla[disla > 0])
        bolge &= ~ndi.binary_dilation(isaretli, structure=disk(3))
    return bolge


def sayim_ozeti(e):
    e = np.asarray(e, dtype=float)
    if len(e) == 0:
        return dict(n=0, mae=np.nan, rmse=np.nan, yanlilik=np.nan, tam_eslesme=np.nan)
    return dict(n=len(e), mae=np.abs(e).mean(), rmse=np.sqrt((e ** 2).mean()), yanlilik=e.mean(), tam_eslesme=(e == 0).mean())


def iou_eslestir(etiket_a, etiket_b, esik=0.5):
    """Bire bir eşleştirme: IoU >= 0,50 çiftleri en yüksek IoU'dan başlayarak atanır."""
    ciftler = []
    a_ids = [k for k in np.unique(etiket_a) if k > 0]
    for a in a_ids:
        ma = etiket_a == a
        adaylar = np.unique(etiket_b[ma])
        for b in adaylar[adaylar > 0]:
            mb = etiket_b == b
            iou = (ma & mb).sum() / (ma | mb).sum()
            if iou >= esik:
                ciftler.append((iou, int(a), int(b)))
    ciftler.sort(reverse=True)
    kullanilan_a, kullanilan_b, sonuc = set(), set(), []
    for iou, a, b in ciftler:
        if a in kullanilan_a or b in kullanilan_b:
            continue
        kullanilan_a.add(a); kullanilan_b.add(b)
        sonuc.append((a, b, iou))
    return sonuc
