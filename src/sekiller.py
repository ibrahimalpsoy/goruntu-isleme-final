# Şekiller. Ham görüntü içermeyenler figures/ klasörüne, ham görüntü veya maske içerenler ozel_teslim/ klasörüne yazılır.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .ayarlar import SEKIL, OZEL, TUM, BIRINCI, SEKIL_OZ, DOKU
from .veri import oku, yollar
from . import isleme as I

plt.rcParams.update({"font.size": 11, "figure.dpi": 72})
RENK = {"01": "#1f77b4", "02": "#d62728", "A": "#2ca02c", "B": "#9467bd"}


def kaydet(fig, ad, ozel=False, dpi=150, goster=True):
    fig.savefig((OZEL if ozel else SEKIL) / ad, dpi=dpi, bbox_inches="tight")
    if goster and not ozel:
        plt.show()
    plt.close(fig)


def egitim_egrileri(tr, secilen):
    fig, axes = plt.subplots(2, 1, figsize=(8, 7))
    for ax, k, b in zip(axes, ["loss", "dice"], ["BCE + Dice kaybı", "Dice"]):
        ax.plot(tr.epoch, tr[f"train_{k}"], "o-", ms=3, label="Eğitim (yamalar)")
        ax.plot(tr.epoch, tr[f"val_{k}"], "s-", ms=3, label="Doğrulama (32 tam kare, ST)")
        ax.axvline(secilen, color="gray", ls=":", label=f"Seçilen epoch {secilen}")
        ax.set_xlabel("Epoch"); ax.set_title(b); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(h_pad=1.5)
    kaydet(fig, "unet_egitim_egrileri.png")


def sayim_grafigi(seg):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharey=False)
    for ax, s in zip(axes, ["01", "02"]):
        v = seg[(seg.sequence == s) & seg.split.isin(["test", "val"])].sort_values("frame")
        ref = v[v.yontem == "A"]
        ax.plot(ref.frame, ref.referans_sayi, "k-", lw=2, label="Referans (TRA)")
        for y in ["A", "B"]:
            w = v[v.yontem == y]
            ax.plot(w.frame, w.tahmin_sayi, "o--", ms=4, color=RENK[y], label=f"Yöntem {y}")
        ax.axvspan(16.5, 21.5, color="#eeeeee")
        ax.set_title(f"Sekans {s}: kare başına çekirdek sayısı (test 0-16, doğrulama 22-37)")
        ax.set_xlabel("Kare"); ax.set_ylabel("Çekirdek sayısı"); ax.legend(ncol=3, fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(h_pad=1.5)
    kaydet(fig, "sayim_kare.png")


def dagilim(cek, oz=("ortalama", "alan", "kontrast")):
    dev = cek[cek.split == "dev"]
    fig, axes = plt.subplots(len(oz), 2, figsize=(11, 3.3 * len(oz)))
    for r, c in enumerate(oz):
        for k, y in enumerate(["A", "B"]):
            ax = axes[r, k]
            d = dev[dev.yontem == y]
            kutu = np.linspace(min(d[c].min(), dev[c].min()), np.percentile(dev[c], 99.5), 40)
            for s in ["01", "02"]:
                ax.hist(d[d.sequence == s][c], bins=kutu, alpha=0.55, color=RENK[s], label=f"{s} (n={int((d.sequence == s).sum())})", density=True)
            ax.set_title(f"Yöntem {y}: {c}"); ax.legend(fontsize=8)
            ins = ax.inset_axes([0.62, 0.3, 0.35, 0.4])
            ins.boxplot([d[d.sequence == s][c] for s in ["01", "02"]], tick_labels=["01", "02"], showfliers=False)
            ins.tick_params(labelsize=7)
    fig.tight_layout()
    kaydet(fig, "dagilim_histogram_kutu.png")


def sacilim(cek, x="dairesellik", y="farklilik"):
    dev = cek[cek.split == "dev"]
    fig, axes = plt.subplots(2, 1, figsize=(8, 10))
    for ax, yy in zip(axes, ["A", "B"]):
        d = dev[dev.yontem == yy]
        for s in ["01", "02"]:
            w = d[d.sequence == s]
            ax.scatter(w[x], w[y], s=5, alpha=0.4, color=RENK[s], label=f"{s} (n={len(w)})")
        ax.set_xlabel(x); ax.set_ylabel(y); ax.set_title(f"Yöntem {yy}: {x} ve {y} (geliştirme çekirdekleri)"); ax.legend()
    fig.tight_layout(h_pad=1.5)
    kaydet(fig, "sacilim.png")


def korelasyon(cek):
    fig, axes = plt.subplots(2, 1, figsize=(10, 18))
    for ax, y in zip(axes, ["A", "B"]):
        d = cek[(cek.split == "dev") & (cek.yontem == y)][TUM].replace([np.inf, -np.inf], np.nan)
        d = d.loc[:, d.nunique() > 1]
        c = d.corr(method="spearman")
        im = ax.imshow(c, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(c)), c.columns, rotation=90, fontsize=8); ax.set_yticks(range(len(c)), c.columns, fontsize=8)
        ax.set_title(f"Yöntem {y}: Spearman korelasyonu (geliştirme)")
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout(h_pad=2)
    kaydet(fig, "korelasyon.png", dpi=120)


def siralama(sel):
    fig, ax = plt.subplots(figsize=(9, 7))
    ust = set()
    for y in ["A", "B"]:
        ust |= set(sel[sel.yontem == y].nlargest(10, "fisher").oznitelik)
    ust = sorted(ust, key=lambda c: -sel[(sel.yontem == "A") & (sel.oznitelik == c)].fisher.max())
    yy = np.arange(len(ust))
    for k, y in enumerate(["A", "B"]):
        s = sel[sel.yontem == y].set_index("oznitelik").fisher.reindex(ust)
        ax.barh(yy + (k - 0.5) * 0.4, s, 0.4, color=RENK[y], label=f"Yöntem {y}")
    ax.set_yticks(yy, ust); ax.invert_yaxis(); ax.set_xlabel("Fisher puanı (geliştirme)")
    ax.set_title("İki yöntemde ilk 10'a giren özniteliklerin Fisher puanları"); ax.legend(); ax.grid(axis="x", alpha=0.3)
    kaydet(fig, "siralama.png")


def karisiklik_matrisleri(tah, deneyler=("D06", "D07", "D12", "D14", "D15", "D16")):
    t = tah[tah.grup == "test"]
    fig, axes = plt.subplots(len(deneyler), 2, figsize=(8, 3.0 * len(deneyler)))
    for r, d in enumerate(deneyler):
        for k, y in enumerate(["A", "B"]):
            ax = axes[r, k]
            v = t[(t.deney == d) & (t.yontem == y)]
            kare = v.birim.iloc[0] == "kare"
            sut = [0, 1, -1] if kare else [0, 1]
            m = np.array([[int(((v.gercek == g) & (v.tahmin == p)).sum()) for p in sut] for g in [0, 1]])
            ax.imshow(m, cmap="Blues")
            for i in range(2):
                for j in range(len(sut)):
                    ax.text(j, i, m[i, j], ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "black")
            ax.set_xticks(range(len(sut)), ["01", "02", "karar yok"][:len(sut)]); ax.set_yticks([0, 1], ["01", "02"])
            ax.set_title(f"{y}-{d} ({'kare' if kare else 'çekirdek'}, n={len(v)})", fontsize=10)
            ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
    fig.tight_layout()
    kaydet(fig, "karisiklik_test.png", dpi=130)


def deney_ozeti(met):
    t = met[met.grup == "test"]
    dn = [f"D{i:02d}" for i in range(1, 17)]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(dn))
    for k, y in enumerate(["A", "B"]):
        v = t[t.yontem == y].set_index("deney").reindex(dn).dengeli_dogruluk
        ax.bar(x + (k - 0.5) * 0.4, v, 0.4, color=RENK[y], label=f"Yöntem {y}")
    ax.axhline(0.5, color="gray", ls=":")
    ax.axvspan(10.5, 13.5, color="#f2f2f2"); ax.axvspan(14.5, 15.5, color="#f2f2f2")
    ax.set_xticks(x, dn); ax.set_ylim(0.3, 1.05); ax.set_ylabel("Dengeli doğruluk (test)")
    ax.set_title("32 ana deneyin test sonuçları (gri alan: kare düzeyi deneyler D12-D14, D16)"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    kaydet(fig, "deney_ozeti_test.png")


# ---------------- Ham görüntü içeren şekiller (özel teslim) ----------------
def maske_karsilastirma(kareler):
    fig, axes = plt.subplots(len(kareler), 6, figsize=(20, 3.6 * len(kareler)))
    for r, (s, f, ref) in enumerate(kareler):
        p = yollar(s, f)
        img = oku(p["ham"]); rm = oku(p[ref]) > 0
        ha, ea = I.etiket_oku("A", s, f); hb, eb = I.etiket_oku("B", s, f)
        for ax, a, b in zip(axes[r], [img, rm, ha, ea > 0, hb, eb > 0],
                            ["Ham", f"Referans ({ref.upper()})", "A son işlem öncesi", f"A sonrası ({ea.max()} nesne)", "B son işlem öncesi", f"B sonrası ({eb.max()} nesne)"]):
            ax.imshow(a, cmap="gray", vmin=0, vmax=np.percentile(img, 99.5) if a is img else 1)
            ax.set_title(f"{s}/t{f:03} {b}", fontsize=10); ax.axis("off")
    fig.tight_layout()
    kaydet(fig, "maske_karsilastirma.png", ozel=True, dpi=110)
