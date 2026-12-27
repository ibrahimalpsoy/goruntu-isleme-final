# Projede kullandığım sabit ayarlar. Ölçüm kurallarını deneylerden önce yazdım.
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "data" / "Fluo-N2DH-GOWT1"
SONUC = KOK / "results"
SEKIL = KOK / "figures"
OZEL = KOK / "ozel_teslim"          # ham görüntü içeren şekiller ve ağırlıklar (depoya konmuyor)
UNET = KOK / "unet_cikti"           # U-Net defterinin çıktıları (best_model.pth, binary/, training.csv)

OGRENCI_SON_BES = "29040"
SEED = int(OGRENCI_SON_BES) + 2026  # 31066
SEKANSLAR = ["01", "02"]
SINIF = {"01": 0, "02": 1}
KARE_SAYISI = 92


def grup(i):
    if i <= 16:
        return "test"
    if 22 <= i <= 37:
        return "val"
    if i >= 43:
        return "dev"
    return "tampon"


# ---- Yöntem A: vizedeki klasik yöntem (final_pipeline.json) ----
A_VIZE = {"filtre": ("gauss", 5), "esik": 3, "acma": 3, "delik_doldurma": True, "min_alan": 400, "ayirma": None}

# ---- Ortak son işlem (A ve B'ye aynı uygulanır) ----
# Değerleri yalnız geliştirme ve doğrulama karelerine bakarak seçtim (bkz. main.ipynb bölüm 4).
SON_ISLEM = {"delik_doldurma": True, "acma": 3, "min_alan": 400, "watershed_min_mesafe": 8, "kenar_kurali": "kenara değen nesne öznitelik tablosuna girmez, sayımda tutulur"}

# ---- Öznitelik ölçüm kuralları ----
GLCM_L = 32
GLCM_D = 1
GLCM_ACILAR = [0, 45, 90, 135]
ENTROPI_KUTU = 256
EPS_FISHER = 1e-12
KORELASYON_ESIGI = 0.90
BOYUTLAR = [10, 5, 3, 1]

BIRINCI = ["ortalama", "medyan", "std", "min", "maks", "carpiklik", "basiklik", "entropi"]
SEKIL_OZ = ["alan", "cevre", "dairesellik", "dis_merkezlik", "doluluk", "buyuk_eksen", "kucuk_eksen", "eksen_orani"]
DOKU = ["kontrast", "farklilik", "homojenlik", "enerji", "asm", "korelasyon", "ortak_entropi", "en_yuksek_olasilik"]
TUM = BIRINCI + SEKIL_OZ + DOKU
