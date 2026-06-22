"""
Adım 6a — Sağlamlık testi karşılaştırması.
EC_Branching_YesNo=False (orijinal) ile EC_Branching_YesNo=True (sağlamlık)
M=500 taramalarının yan yana karşılaştırması.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# Veri yükle
# ----------------------------------------------------------------------
df_false = pd.read_csv(r"C:\Users\kaana\OneDrive\Masaüstü\ABM_2D_Model_Files_Figures\MgScan_M500_results.csv")          # EC_Branching=False
df_true  = pd.read_csv(r"C:\Users\kaana\OneDrive\Masaüstü\ABM_2D_Model_Files_Figures\MgScan_M500_ECBranchTrue_results.csv")  # EC_Branching=True

M = int(df_false["M"].iloc[0])
sqrtM = np.sqrt(M)

# ----------------------------------------------------------------------
# Karşılaştırma figürü — 3 panel, her panelde iki eğri
# ----------------------------------------------------------------------
metrikler = [
    ("reached_tumor", "reached_tumor_std",
     "Tümöre ulaşma olasılığı", "(a) Tümöre Ulaşma", "o"),
    ("total_loops", "total_loops_std",
     "Ortalama toplam döngü sayısı", "(b) Anastomoz Döngüleri", "s"),
    ("tip_cells_final", "tip_cells_final_std",
     "Son tip hücre sayısı", "(c) Tip Hücre Sayısı", "^"),
]

fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

for ax, (col, scol, ylabel, title, isaret) in zip(axes, metrikler):
    # EC_Branching=False (orijinal)
    yerr_f = df_false[scol] / sqrtM
    ax.errorbar(df_false["Mg"], df_false[col], yerr=yerr_f,
                marker=isaret, capsize=3, color="tab:blue",
                linewidth=2, markersize=7,
                label="EC_Branching=False (orijinal)")

    # EC_Branching=True (sağlamlık)
    yerr_t = df_true[scol] / sqrtM
    ax.errorbar(df_true["Mg"], df_true[col], yerr=yerr_t,
                marker=isaret, capsize=3, color="tab:orange",
                linewidth=2, markersize=7, linestyle="--",
                label="EC_Branching=True (sağlamlık)")

    # Optimum bölge gölgesi
    ax.axvspan(7.0, 8.0, color="gold", alpha=0.15)

    # Tepe noktalarını işaretle
    tepe_f = df_false.loc[df_false[col].idxmax(), "Mg"]
    tepe_t = df_true.loc[df_true[col].idxmax(), "Mg"]
    ax.axvline(tepe_f, color="tab:blue", linestyle=":", alpha=0.5)
    ax.axvline(tepe_t, color="tab:orange", linestyle=":", alpha=0.5)

    ax.set_xlabel("Magnezyum konsantrasyonu [Mg$^{2+}$] (mM)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")

fig.suptitle(
    "Sağlamlık testi: Magnezyum optimumunun EC_Branching seçimine duyarlılığı "
    f"(M = {M} realizasyon)",
    fontsize=13, fontweight="bold", y=1.02)
fig.tight_layout()

fig_path = r"C:\Users\kaana\OneDrive\Masaüstü\ABM_2D_Model_Files_Figures\MgScan_M500_RobustnessComparison.png"
fig.savefig(fig_path, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"Kıyaslama figürü kaydedildi: {fig_path}")

# ----------------------------------------------------------------------
# Sayısal karşılaştırma tablosu
# ----------------------------------------------------------------------
print("\n" + "=" * 90)
print(f"{'KARŞILAŞTIRMA: EC_Branching=False vs EC_Branching=True (M=' + str(M) + ')':^90}")
print("=" * 90)

karsi_satir = []
for col, scol, ylabel, *_ in metrikler:
    # Tepe konumları
    tepe_f_mg = df_false.loc[df_false[col].idxmax(), "Mg"]
    tepe_f_val = df_false[col].max()
    tepe_t_mg = df_true.loc[df_true[col].idxmax(), "Mg"]
    tepe_t_val = df_true[col].max()

    # Kat artışları
    baz_f = df_false.iloc[0][col]
    baz_t = df_true.iloc[0][col]
    kat_f = tepe_f_val / baz_f if baz_f != 0 else np.nan
    kat_t = tepe_t_val / baz_t if baz_t != 0 else np.nan

    karsi_satir.append({
        "Metrik": ylabel,
        "Tepe_False_mM": tepe_f_mg,
        "Tepe_False_deger": round(tepe_f_val, 3),
        "Kat_False": round(kat_f, 2),
        "Tepe_True_mM": tepe_t_mg,
        "Tepe_True_deger": round(tepe_t_val, 3),
        "Kat_True": round(kat_t, 2),
        "Tepe_kayma_mM": tepe_t_mg - tepe_f_mg,
    })

karsi = pd.DataFrame(karsi_satir)
print(karsi.to_string(index=False))

karsi_path = r"C:\Users\kaana\OneDrive\Masaüstü\ABM_2D_Model_Files_Figures\MgScan_M500_RobustnessTable.csv"
karsi.to_csv(karsi_path, index=False)
print(f"\nKıyaslama tablosu kaydedildi: {karsi_path}")

# ----------------------------------------------------------------------
# Konsantrasyon-bazlı detaylı karşılaştırma
# ----------------------------------------------------------------------
print("\n" + "=" * 90)
print("KONSANTRASYON-BAZLI DETAY (False -> True)")
print("=" * 90)
print(f"{'[Mg]':>6} | {'ReachedTumor':>23} | {'TotalLoops':>20} | {'TipCells':>16}")
print(f"{'(mM)':>6} | {'False -> True':>23} | {'False -> True':>20} | {'False -> True':>16}")
print("-" * 90)
for i in range(len(df_false)):
    mg = df_false["Mg"].iloc[i]
    rt_f, rt_t = df_false["reached_tumor"].iloc[i], df_true["reached_tumor"].iloc[i]
    tl_f, tl_t = df_false["total_loops"].iloc[i], df_true["total_loops"].iloc[i]
    tc_f, tc_t = df_false["tip_cells_final"].iloc[i], df_true["tip_cells_final"].iloc[i]
    print(f"{mg:>6.1f} | {rt_f:>9.3f} -> {rt_t:>9.3f}    | "
          f"{tl_f:>8.1f} -> {tl_t:>8.1f} | "
          f"{tc_f:>6.2f} -> {tc_t:>6.2f}")