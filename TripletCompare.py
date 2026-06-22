"""
Üç taramanın karşılaştırması:
1. Orijinal (a_n=True, a_e=True, EC_Branching=False)
2. EC_Branching=True (a_n=True, a_e=True, EC_Branching=True)
3. a_n=False (a_n=False, a_e=True, EC_Branching=False)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Veri yükle
df_orig    = pd.read_csv(r"C:\Users\kaana\OneDrive\Masaüstü\ABM_2D_Model_Files_Figures\MgScan_M500_results.csv")
df_ecbranch = pd.read_csv(r"C:\Users\kaana\OneDrive\Masaüstü\ABM_2D_Model_Files_Figures\MgScan_M500_ECBranchTrue_results.csv")
df_anfalse = pd.read_csv(r"C:\Users\kaana\OneDrive\Masaüstü\ABM_2D_Model_Files_Figures\MgScan_M500_anFalse_results.csv")

M = int(df_orig["M"].iloc[0])
sqrtM = np.sqrt(M)

# Konfigürasyon
config = [
    (df_orig,    "tab:blue",   "-",  "Orijinal (a_n=T, EC_B=F)"),
    (df_ecbranch, "tab:orange", "--", "EC_Branching=T (a_n=T)"),
    (df_anfalse, "tab:green",  "-.", "a_n=False (EC_B=F)"),
]

metrikler = [
    ("reached_tumor", "reached_tumor_std",
     "Tümöre ulaşma olasılığı", "(a) Tümöre Ulaşma", "o"),
    ("total_loops", "total_loops_std",
     "Ortalama toplam döngü sayısı", "(b) Anastomoz Döngüleri", "s"),
    ("tip_cells_final", "tip_cells_final_std",
     "Son tip hücre sayısı", "(c) Tip Hücre Sayısı", "^"),
]

# ----------------------------------------------------------------------
# Üçlü karşılaştırma figürü
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

for ax, (col, scol, ylabel, title, isaret) in zip(axes, metrikler):
    for df, renk, stil, etiket in config:
        yerr = df[scol] / sqrtM
        ax.errorbar(df["Mg"], df[col], yerr=yerr,
                    marker=isaret, capsize=3, color=renk,
                    linewidth=2, markersize=6, linestyle=stil,
                    label=etiket, alpha=0.85)

    ax.axvspan(7.0, 8.0, color="gold", alpha=0.12)

    ax.set_xlabel("Magnezyum konsantrasyonu [Mg$^{2+}$] (mM)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="best")

fig.suptitle(
    "Üçlü sağlamlık karşılaştırması: Magnezyum optimumunun model seçimlerine duyarlılığı "
    f"(M = {M} realizasyon)",
    fontsize=13, fontweight="bold", y=1.02)
fig.tight_layout()

fig.savefig("MgScan_M500_TripleComparison.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Üçlü karşılaştırma figürü kaydedildi.")

# ----------------------------------------------------------------------
# Tablo: tepe konumları ve kat artışları
# ----------------------------------------------------------------------
print("\n" + "=" * 100)
print(f"{'TEPE KONUMLARI VE KAT ARTIŞLARI':^100}")
print("=" * 100)

rows = []
for col, scol, ylabel, *_ in metrikler:
    row = {"Metrik": ylabel}
    for df, _, _, etiket in config:
        baz = df.iloc[0][col]
        tepe_idx = df[col].idxmax()
        tepe_mg = df.loc[tepe_idx, "Mg"]
        tepe_val = df[col].max()
        kat = tepe_val / baz if baz != 0 else np.nan
        row[f"{etiket}_tepe_mM"] = tepe_mg
        row[f"{etiket}_tepe_val"] = round(tepe_val, 3)
        row[f"{etiket}_kat"] = round(kat, 2)
    rows.append(row)

tablo = pd.DataFrame(rows)
print(tablo.to_string(index=False))
tablo.to_csv("MgScan_M500_TripleComparisonTable.csv", index=False)
print("\nKıyas tablosu kaydedildi.")

# ----------------------------------------------------------------------
# Detaylı konsantrasyon karşılaştırması (yalnızca a_n etkisi için baz değerler)
# ----------------------------------------------------------------------
print("\n" + "=" * 90)
print("BAZ KONSANTRASYON (0.8 mM) - MODEL SEÇİMİNİN ETKİSİ")
print("=" * 90)
for col, _, ylabel, *_ in metrikler:
    o = df_orig.iloc[0][col]
    e = df_ecbranch.iloc[0][col]
    a = df_anfalse.iloc[0][col]
    print(f"{ylabel:30s}: orig={o:.3f}, EC_B=T={e:.3f}, a_n=F={a:.3f}")

print("\n" + "=" * 90)
print("OPTIMUM (7.5 mM) - MODEL SEÇİMİNİN ETKİSİ")
print("=" * 90)
mg_idx = df_orig.index[df_orig["Mg"] == 7.5][0]
for col, _, ylabel, *_ in metrikler:
    o = df_orig.iloc[mg_idx][col]
    e = df_ecbranch.iloc[mg_idx][col]
    a = df_anfalse.iloc[mg_idx][col]
    print(f"{ylabel:30s}: orig={o:.3f}, EC_B=T={e:.3f}, a_n=F={a:.3f}")