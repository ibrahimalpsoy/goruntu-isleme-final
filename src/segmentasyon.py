# Yöntem A (klasik), U-Net tahmini (yöntem B) ve iki yönteme ortak son işlem
import time

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import label
from skimage.morphology import disk
from skimage.segmentation import watershed
from torch import nn

from .ayarlar import A_VIZE, SON_ISLEM


# ---------------- Yöntem A ----------------
def a_ham_maske(img):
    """Vizedeki yöntemin segmentasyon kısmı: 5x5 Gauss filtresi ve sabit eşik (> 3)."""
    k = A_VIZE["filtre"][1]
    return cv2.GaussianBlur(img, (k, k), 0) > A_VIZE["esik"]


def vize_pipeline(img):
    """Vizede seçtiğim pipeline'ın birebir hali (karşılaştırma için): eşik, açma, delik doldurma, alan > 400, ayırma yok."""
    m = a_ham_maske(img)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disk(A_VIZE["acma"]).astype(np.uint8)).astype(bool)
    m = ndi.binary_fill_holes(m)
    m = kucukleri_sil(m, A_VIZE["min_alan"])
    return label(m, connectivity=2)


# ---------------- Ortak son işlem ----------------
def kucukleri_sil(maske, min_alan):
    lab, n = ndi.label(maske, structure=np.ones((3, 3)))
    if n == 0:
        return maske.astype(bool)
    alan = np.bincount(lab.ravel())
    tut = alan >= min_alan
    tut[0] = False
    return tut[lab]


def temizle(maske, ayar=SON_ISLEM):
    """Delik doldurma, açma (disk), küçük bileşen silme."""
    m = maske.astype(bool)
    if ayar.get("delik_doldurma"):
        m = ndi.binary_fill_holes(m)
    if ayar.get("acma"):
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disk(ayar["acma"]).astype(np.uint8)).astype(bool)
    return kucukleri_sil(m, ayar.get("min_alan", 0))


def ayir(maske, ayar=SON_ISLEM):
    """Uzaklık dönüşümü + yerel maksimum işaretçileri + işaretçi kontrollü watershed. Birleşmiş tam karede yapılır."""
    md = ayar.get("watershed_min_mesafe")
    if not md:
        return label(maske, connectivity=2)
    mesafe = ndi.distance_transform_edt(maske)
    bilesen = label(maske, connectivity=2)
    tepe = peak_local_max(mesafe, min_distance=md, labels=bilesen, exclude_border=False)
    isaret = np.zeros(maske.shape, np.int32)
    isaret[tuple(tepe.T)] = np.arange(1, len(tepe) + 1)
    # işaretçisi olmayan bileşen kalmasın
    eksik = set(np.unique(bilesen)) - {0} - set(np.unique(bilesen[isaret > 0]))
    for k, b in enumerate(sorted(eksik), start=len(tepe) + 1):
        yy, xx = np.nonzero(bilesen == b)
        j = np.argmax(mesafe[yy, xx])
        isaret[yy[j], xx[j]] = k
    et = watershed(-mesafe, isaret, mask=maske)
    alan = np.bincount(et.ravel())
    kucuk = np.where(alan < ayar.get("min_alan", 0))[0]
    et[np.isin(et, kucuk[kucuk > 0])] = 0
    return _yeniden_numarala(et)


def _yeniden_numarala(et):
    u = np.unique(et)
    u = u[u > 0]
    harita = np.zeros(et.max() + 1, np.int32)
    harita[u] = np.arange(1, len(u) + 1)
    return harita[et]


def son_islem(maske, ayar=SON_ISLEM):
    return ayir(temizle(maske, ayar), ayar)


def kenara_degen(etiket):
    kenar = np.unique(np.concatenate([etiket[0], etiket[-1], etiket[:, 0], etiket[:, -1]]))
    return set(int(k) for k in kenar if k > 0)


# ---------------- Yöntem B: U-Net (UNet_Starter.ipynb ile aynı mimari ve tahmin) ----------------
P = 256


def _block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList([_block(a, b) for a, b in [(1, 16), (16, 32), (32, 64), (64, 128)]])
        self.pool = nn.MaxPool2d(2)
        self.bridge = _block(128, 256)
        sizes = [128, 64, 32, 16]
        self.up = nn.ModuleList([nn.ConvTranspose2d(2 * b, b, 2, 2) for b in sizes])
        self.decoder = nn.ModuleList([_block(2 * b, b) for b in sizes])
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        skips = []
        for enc in self.encoder:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bridge(x)
        for up, dec, skip in zip(self.up, self.decoder, reversed(skips)):
            x = dec(torch.cat([up(x), skip], 1))
        return self.out(x)


def unet_yukle(yol):
    m = UNet()
    m.load_state_dict(torch.load(yol, map_location="cpu", weights_only=True))
    m.eval()
    return m


@torch.inference_mode()
def unet_tahmin(model, x, lo, hi, bs=8):
    H, W = x.shape
    pad = ((0, (-H) % P), (0, (-W) % P))
    t = torch.from_numpy(np.ascontiguousarray(np.pad(x, pad, mode="edge"))).float().unsqueeze(0)
    t = ((t - lo) / (hi - lo)).clamp(0, 1)
    yama = t.unfold(1, P, P).unfold(2, P, P).reshape(-1, 1, P, P)
    tah = [(model(yama[j:j + bs]).sigmoid() >= 0.5).numpy() for j in range(0, len(yama), bs)]
    m = np.concatenate(tah).reshape(-1, (W + P - 1) // P, P, P).transpose(0, 2, 1, 3).reshape(-1, ((W + P - 1) // P) * P)
    return m[:H, :W]


def zamanla(f, *a):
    t0 = time.perf_counter()
    r = f(*a)
    return r, (time.perf_counter() - t0) * 1000
