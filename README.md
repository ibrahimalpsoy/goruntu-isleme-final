# Görüntü İşleme Final Projesi: Hücre çekirdeklerinden görüntü sekansını belirleme

İbrahim Alpsoy (254329040), Öğretim Üyesi: Doç. Dr. Gökalp Tulum

Fluo-N2DH-GOWT1 eğitim arşivindeki 01 ve 02 sekanslarında vizedeki klasik segmentasyonu (A) ve sıfırdan eğittiğim U-Net'i (B) karşılaştırdım. İki yöntemin maskelerinden her çekirdek için 24 öznitelik çıkarıp sekans kimliğini çekirdek ve kare düzeyinde basit kurallarla tahmin ettim (D01-D16, toplam 32 deney).

| Ana sonuçlar (test) | A | B |
|---|---|---|
| ST Dice (01 / 02) | 0,916 / 0,932 | 0,961 / 0,947 |
| Sayım MAE (01 / 02) | 1,65 / 0,65 | 0,59 / 3,00 |
| **D15 çekirdek dengeli doğruluk** | **0,544** | **0,573** |
| D16 kare dengeli doğruluk | 0,882 | 0,971 |

## Kurulum

```bash
pip install -r requirements.txt
```

Sürümler: Python 3.13, NumPy 2.5, SciPy 1.18, scikit-image 0.26, OpenCV 5.0, PyTorch 2.16 (tamamı `requirements.txt` ve `config.json` içinde).

## Veri

Cell Tracking Challenge eğitim arşivi: https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip
Arşivi `data/` klasörüne açın: `data/Fluo-N2DH-GOWT1/01`, `01_GT`, `01_ST`, `02`, ... Resmî yarışma test arşivi kullanılmadı. Ham görüntüler ve maskeler depoya konmadı.

## Çalıştırma sırası

1. **U-Net eğitimi:** `UNet_Starter.ipynb` defterini Google Colab'da GPU ile çalıştırın. Defterde `SON_BES = '29040'` ve `PILOT = False` ayarlı. Pilot denemesi `PILOT = True` ile yapılır. Defterin sonunda inen ZIP dosyasını `unet_cikti/` klasörüne açın (best_model.pth, training.csv, binary/).
2. **Ana defter:** `main.ipynb` defterini sırayla çalıştırın:
   1. Envanter ve bloklar
   2. Görsel tahmin
   3. A ve B yöntemleri
   4. Son işlem ve etiketleme
   5. Segmentasyon
   6. Öznitelikler
   7. Seçim
   8. D01-D16
   9. Kontroller
   10. Bonus deneyler
   
   Sonuç dosyası varsa defter onu okur. Sıfırdan üretmek için `results/` içindeki ilgili CSV dosyasını silin. Etiket dosyaları `data/etiketler/` altında üretilir.

## Tohum ve donanım

- Seed = 29040 + 2026 = **31066**. Kare seçimi, karıştırma ve U-Net eğitiminde kullanıldı.
- U-Net nihai eğitimi: Google Colab, NVIDIA T4, PyTorch 2.14 (CUDA), 26 epoch, 578 s, seçilen epoch 21.
- U-Net pilot ve diğer bütün işlemler: Linux, 2 çekirdekli Intel Xeon CPU, 8 GB RAM, GPU yok.
- Süreler (CPU): Etiketleme her yöntem için yaklaşık 45 s, öznitelik çıkarımı her yöntem için yaklaşık 35 s, segmentasyon tablosu yaklaşık 5 dk, ana defterin tamamı kayıtlar varken yaklaşık 3 dk.

## Çıktılar

| Dosya | İçerik |
|---|---|
| `config.json` | Bütün parametreler: bloklar, A ayarları, ortak son işlem, U-Net ayarları, öznitelik kuralları, seçimler ve kararlar |
| `results/split.csv` | Sekans, kare, grup, tampon, GT/ST/TRA bilgisi, vize grubu, seed |
| `results/gt_kapsami.csv`, `iz_kesisimleri.csv` | Anotasyon kapsamı ve TRA iz kesişimleri |
| `results/training.csv` | U-Net epoch kaydı (Colab). Pilot kaydı `unet_cikti/pilot/` içinde |
| `results/segmentation.csv`, `segmentation_ozet.csv` | Kare bazlı ST/GT piksel ölçütleri (son işlem öncesi ve sonrası), sayım hatası, süre |
| `results/cells.csv` | Yöntem ve kimliklerle 24 öznitelik ve D15 için çekirdek içi normalize doku (`n_`) |
| `results/frames.csv` | Kare özetleri (72 sütun) |
| `results/selection.csv`, `selection_frames.csv` | Fisher, Cohen d, sıralama, seçim durumu |
| `results/predictions.csv` | Yöntem, deney, grup, örnek kimliği, gerçek, tahmin, D15 uzaklıkları ve D16 oyları |
| `results/metrics.csv` | D01-D16 doğrulama ve test metrikleri |
| `results/glcm_deneyi.csv`, `onisleme_kontrolu.csv`, `sinir_kontrolu*.csv`, `gorsel_tahmin*.csv`, `hata_turleri.csv` | Deneyler ve kontroller |
| `results/bonus_*.csv` | B2, B3, B4 |
| `figures/` | Ham görüntü içermeyen grafikler |

**Özel teslim (depoda yok):** Rapor.pdf (içinde örnek görüntüler olduğu için), rapor kaynağı `rapor/` klasöründe, `best_model.pth`, ham görüntü ve maske içeren şekiller (maske karşılaştırması, hata galerisi, görsel tahmin sayfaları).

## Git kayıtları

- Ayarlar ve test tahminleri: `ddfbe4a`
- Test metrikleri ve kontroller: `6e93aba`

Haricî kod: U-Net mimarisi ve eğitim kodu ders kapsamında verilen başlangıç defterinden alındı. Diğer kod `src/` altında.
