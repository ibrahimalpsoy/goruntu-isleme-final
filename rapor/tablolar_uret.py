# Rapor tablolarını results/ klasöründeki CSV dosyalarından üretir
import json, numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "results"; T = Path(__file__).resolve().parent / "tablolar"
def f(x, n=3):
    return "NA" if pd.isna(x) else f"{x:.{n}f}".replace(".", ",")
def yaz(ad, s): (T / f"{ad}.tex").write_text("\n".join(s) + "\n")
oku = lambda n: pd.read_csv(R / n, dtype={"sequence": str, "sekans": str})

sp = oku("split.csv"); cek = oku("cells.csv"); kap = oku("gt_kapsami.csv")
s = [r"\begin{tabular}{llrrrrrr}\toprule Grup & Sekans & Kare & GT kare (tam) & TRA ort. & A çekirdek & B çekirdek\\\midrule"]
for g in ["dev", "val", "test"]:
    for q in ["01", "02"]:
        v = sp[(sp.split == g) & (sp.sequence == q)]; k = kap[(kap.split == g) & (kap.sequence == q)]
        s.append(f"{ {'dev':'Geliştirme','val':'Doğrulama','test':'Test'}[g]} & {q} & {len(v)} & {len(k)} ({int((k.kapsam=='tam').sum())}) & {f(v.tra_count.mean(),1)} & {len(cek[(cek.yontem=='A')&(cek.split==g)&(cek.sequence==q)])} & {len(cek[(cek.yontem=='B')&(cek.split==g)&(cek.sequence==q)])}\\\\")
yaz("veri", s + [r"\bottomrule\end{tabular}"])

o = oku("segmentation_ozet.csv")
s = [r"\begin{tabular}{lllrrrrrrrrr}\toprule Grup & Yöntem & Sekans & $n_{ST}$ & ST Dice & ST IoU & $n_{GT}$ & GT Dice & $n_{say}$ & MAE & RMSE & ms/kare\\\midrule"]
for g in ["val", "test"]:
    for q in ["01", "02"]:
        for y in ["A", "B"]:
            r = o[(o.grup == g) & (o.sekans == q) & (o.yontem == y)].iloc[0]
            s.append(f"{'Doğrulama' if g=='val' else 'Test'} & {y} & {q} & {r.st_kare} & {f(r.st_dice)} & {f(r.st_iou)} & {r.gt_kare} & {f(r.gt_dice)} & {r.kare_sayim} & {f(r.sayim_mae,2)} & {f(r.sayim_rmse,2)} & {f(r.ms_kare,0)}\\\\")
yaz("segmentasyon", s + [r"\bottomrule\end{tabular}"])
s = [r"\begin{tabular}{lllrrrrrr}\toprule Grup & Yöntem & Sekans & ST kesinlik & ST duyarlılık & GT kesinlik & GT duyarlılık & Yanlılık & Tam eşleşme\\\midrule"]
for g in ["val", "test"]:
    for q in ["01", "02"]:
        for y in ["A", "B"]:
            r = o[(o.grup == g) & (o.sekans == q) & (o.yontem == y)].iloc[0]
            s.append(f"{'Doğrulama' if g=='val' else 'Test'} & {y} & {q} & {f(r.st_kesinlik)} & {f(r.st_duyarlilik)} & {f(r.gt_kesinlik)} & {f(r.gt_duyarlilik)} & {f(r.sayim_yanlilik,2)} & {f(r.sayim_tam_eslesme,2)}\\\\")
yaz("segmentasyon2", s + [r"\bottomrule\end{tabular}"])

sel = oku("selection.csv")
s = [r"\begin{tabular}{llrrrrr}\toprule Yöntem & Öznitelik & 01 ort. $\pm$ ss & 02 ort. $\pm$ ss & Fisher & Cohen d & Sıra\\\midrule"]
for c in ["alan", "dairesellik", "ortalama", "std", "kontrast", "farklilik", "homojenlik"]:
    for y in ["A", "B"]:
        r = sel[(sel.yontem == y) & (sel.oznitelik == c)].iloc[0]
        dg = 0 if c in ("alan",) else 2
        s.append(f"{y} & {c} & {f(r.ort0,dg)} $\\pm$ {f(r.ss0,dg)} & {f(r.ort1,dg)} $\\pm$ {f(r.ss1,dg)} & {f(r.fisher)} & {f(r.cohen_d,2)} & {int(r.sira)}{'*' if r.durum=='ertelendi' else ''}\\\\")
yaz("ayrisma", s + [r"\bottomrule\end{tabular}"])

m = oku("metrics.csv")
ad = {"D01":"Birinci derece (8)","D02":"Şekil (8)","D03":"İkinci derece (8)","D04":"Birinci + şekil (16)","D05":"Birinci + ikinci (16)","D06":"Şekil + ikinci (16)","D07":"Üç grup (24)","D08":"Seçilmiş (10)","D09":"Seçilmiş (5)","D10":"Seçilmiş (3)","D11":"Tek eşik (1)","D12":"Kare, çoğunluk oyu","D13":"Kare, 72 özet","D14":"Kare, 10 özet","D15":"Şekil + norm. doku (16)","D16":"Kare, D15 oyları"}
s = [r"\begin{tabular}{llrrrrrrrr}\toprule & & \multicolumn{4}{c}{Dengeli doğruluk} & \multicolumn{4}{c}{F1}\\ Deney & Girdi & A doğr. & A test & B doğr. & B test & A doğr. & A test & B doğr. & B test\\\midrule"]
for d in ad:
    g = lambda y, gr, c: m[(m.yontem == y) & (m.deney == d) & (m.grup == gr)][c].iloc[0]
    s.append(f"{d} & {ad[d]} & " + " & ".join(f(g(y, gr, 'dengeli_dogruluk')) for y in "AB" for gr in ["val", "test"]) + " & " + " & ".join(f(g(y, gr, 'f1')) for y in "AB" for gr in ["val", "test"]) + r"\\")
    if d in ("D11", "D14"): s.append(r"\midrule")
yaz("deneyler", s + [r"\bottomrule\end{tabular}"])

s = [r"\begin{tabular}{llrrrrr}\toprule Deney & Birim & $n_0/n_1$ (A) & $n_0/n_1$ (B) & Doğruluk A / B & Dengeli d. A / B & F1 A / B\\\midrule"]
for d in ["D07", "D12", "D15", "D16"]:
    a = m[(m.yontem == "A") & (m.deney == d) & (m.grup == "test")].iloc[0]; b = m[(m.yontem == "B") & (m.deney == d) & (m.grup == "test")].iloc[0]
    s.append(f"{d} & {a.birim} & {a.n0}/{a.n1} & {b.n0}/{b.n1} & {f(a.dogruluk)} / {f(b.dogruluk)} & {f(a.dengeli_dogruluk)} / {f(b.dengeli_dogruluk)} & {f(a.f1)} / {f(b.f1)}\\\\")
yaz("sablon3", s + [r"\bottomrule\end{tabular}"])

s = [r"\begin{tabular}{llrrrr}\toprule Yöntem & Deney & Dengeli d. (doğr.) & Dengeli d. (test) & F1 (doğr.) & F1 (test)\\\midrule"]
for y in "AB":
    for d in ["D06", "D07", "D15"]:
        g = lambda gr, c: m[(m.yontem == y) & (m.deney == d) & (m.grup == gr)][c].iloc[0]
        s.append(f"{y} & {d} & {f(g('val','dengeli_dogruluk'))} & {f(g('test','dengeli_dogruluk'))} & {f(g('val','f1'))} & {f(g('test','f1'))}\\\\")
    g = lambda d, gr: m[(m.yontem == y) & (m.deney == d) & (m.grup == gr)].dengeli_dogruluk.iloc[0]
    s.append(f"{y} & D15 - D06 (yp) & {f(100*(g('D15','val')-g('D06','val')),1)} & {f(100*(g('D15','test')-g('D06','test')),1)} & & \\\\")
    s.append(f"{y} & D07 - D06 (yp) & {f(100*(g('D07','val')-g('D06','val')),1)} & {f(100*(g('D07','test')-g('D06','test')),1)} & & \\\\" + (r"\midrule" if y == "A" else ""))
yaz("d15", s + [r"\bottomrule\end{tabular}"])

on = oku("onisleme_kontrolu.csv"); b2 = oku("bonus_b2.csv")
s = [r"\begin{tabular}{llll}\toprule Deney & Ortak örnek & Karşılaştırma (test dengeli doğruluk) & Fark ve yorum\\\midrule"]
for y in "AB":
    v = on[(on.yontem == y) & (on.grup == "test")].set_index("surum").dengeli_dogruluk
    n = int(m[(m.yontem == y) & (m.deney == "D07") & (m.grup == "test")][["n0", "n1"]].sum(axis=1).iloc[0])
    s.append(f"D07 ön işleme ({y}) & {n} çekirdek & ham {f(v['ham'])} / min-maks {f(v['minmaks'])} / CLAHE {f(v['clahe'])} & normalizasyon parlaklığı siliyor\\\\")
ta, tb = b2.a_tahmin == b2.gercek, b2.b_tahmin == b2.gercek
bd = lambda t: np.mean([((t == c) & (b2.gercek == c)).sum() / (b2.gercek == c).sum() for c in (0, 1)])
s.append(f"B2 (bonus) & {len(b2)} GT çekirdeği & A-D07 {f(bd(b2.a_tahmin))} / B-D07 {f(bd(b2.b_tahmin))} & ikisi doğru {int((ta&tb).sum())}, ikisi yanlış {int((~ta&~tb).sum())}, ayrışan 0\\\\")
yaz("kontrol", s + [r"\bottomrule\end{tabular}"])

so = pd.read_csv(R / "sinir_kontrolu_ozet.csv", index_col=0)
s = [r"\begin{tabular}{lrrrr}\toprule Ölçü & A ort. & B ort. & A medyan & B medyan\\\midrule"] + [f"{i} & {f(r.A_ort,3)} & {f(r.B_ort,3)} & {f(r.A_med,3)} & {f(r.B_med,3)}\\\\" for i, r in so.iterrows()]
yaz("sinir", s + [r"\bottomrule\end{tabular}"])

b3 = oku("bonus_b3.csv")
nm = {"kare_ortalamasi": "Tüm karenin ortalaması (1)", "arka_plan_8": "Arka planın 8 yoğunluk özelliği", "cekirdek_ort_A": "Çekirdek ortalamalarının ortalaması, A", "cekirdek_ort_B": "Çekirdek ortalamalarının ortalaması, B"}
s = [r"\begin{tabular}{lrr}\toprule Girdi & Doğrulama & Test\\\midrule"] + [f"{nm[g]} & {f(b3[(b3.girdi==g)&(b3.grup=='val')].dengeli_dogruluk.iloc[0])} & {f(b3[(b3.girdi==g)&(b3.grup=='test')].dengeli_dogruluk.iloc[0])}\\\\" for g in nm]
s.append(f"D13 (72 özet), A / B & {f(m[(m.yontem=='A')&(m.deney=='D13')&(m.grup=='val')].dengeli_dogruluk.iloc[0])} / {f(m[(m.yontem=='B')&(m.deney=='D13')&(m.grup=='val')].dengeli_dogruluk.iloc[0])} & {f(m[(m.yontem=='A')&(m.deney=='D13')&(m.grup=='test')].dengeli_dogruluk.iloc[0])} / {f(m[(m.yontem=='B')&(m.deney=='D13')&(m.grup=='test')].dengeli_dogruluk.iloc[0])}\\\\")
yaz("b3", s + [r"\bottomrule\end{tabular}"])

g = oku("glcm_deneyi.csv")
s = [r"\begin{tabular}{lllrrrr}\toprule Yöntem & Ayar & Sekans & Nesne (kullanılabilir) & Kontrast & Homojenlik & Korelasyon NA\\\midrule"] + [f"{r.yontem} & L={r.L}, d={r.d} & {r.sekans} & {r.nesne} ({r.kullanilabilir}) & {f(r.kontrast_ort,2)} & {f(r.homojenlik_ort,3)} & {r.korelasyon_na}\\\\" for r in g.itertuples()]
yaz("glcm", s + [r"\bottomrule\end{tabular}"])
print("ok")
