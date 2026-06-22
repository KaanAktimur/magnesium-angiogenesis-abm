"""
==============================================================================
  MAGNEZYUM GÖRSELLEŞTİRME SCRIPTI  (ana simülasyonu ÇALIŞTIRMAZ)
==============================================================================
  Bu script yalnızca ana ABM kodunun ürettiği CSV çıktılarını okur ve
  yayın kalitesinde grafikler üretir. Simülasyon uzun sürdüğü için
  grafik düzenlemelerini burada, saniyeler içinde yapabilirsiniz.

  ÜRETİLEN GRAFİKLER:
    A) TAF gradyanı × Mg ilişkisi (2 panel)
       A1 - Etkin kemotaktik kuvvet (k·∇c) Mg ile nasıl güçlenir
       A2 - Farklı Mg'lerde tip hücrelerin TAF alanında uzaysal dağılımı
    B) Mg → (k, P_p, P_m) parametre ilişkileri (3 panel + biyolojik yol)
    C) Birleşik özet figür (modülasyon + ağ metrikleri)

  KULLANIM:
    1) Aşağıdaki OUTPUT_DIR'i kendi çıktı klasörünüze göre ayarlayın
    2) python mg_gorsellestirme.py
==============================================================================
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm

# ==============================================================================
# AYARLAR — kendi klasörünüze göre değiştirin
# ==============================================================================
# Ana kodun çıktı klasörü (CSV'lerin bulunduğu yer)
OUTPUT_DIR = r"C:\Users\kaana\OneDrive\Masaüstü\ABM_2D_Model_Files_Figures"

# Grafiklerin kaydedileceği klasör (aynı yer olabilir)
SAVE_DIR = OUTPUT_DIR

# Kalibre modülasyon parametreleri (mg_kalibrasyon.py'den)
MG_PARAMS = dict(f_min=1.000, f_max=2.367, K=5.013,
                 n=4.847, K_tox=9.686, m=11.945)

# Baz (fizyolojik) parametre değerleri
P_M_0 = 1.0
P_P_0 = 5e-2
K_0 = 100

# Taranan konsantrasyonlar
MG_VALUES = [0.8, 2.5, 5.0, 6.0, 7.0, 7.5, 8.0, 10.0, 12.0, 15.0]


# ==============================================================================
# Modülasyon fonksiyonu (ana koddakiyle birebir aynı)
# ==============================================================================
def mg_modulation(Mg, f_min, f_max, K, n, K_tox, m):
    """İki fazlı (biphasic) magnezyum modülasyon faktörü."""
    Mg = np.asarray(Mg, dtype=float)
    rising = Mg**n / (K**n + Mg**n)
    falling = K_tox**m / (K_tox**m + Mg**m)
    return f_min + (f_max - f_min) * rising * falling


# ==============================================================================
# A1) TAF gradyanı × Mg — Etkin kemotaktik kuvvet
# ==============================================================================
def plot_A1_chemotactic_force(ax):
    """
    TAF alanı c(x,y) = x sabittir, gradyanı ∇c = 1 (x yönünde).
    Ama tip hücrenin hissettiği kemotaktik yanlılık k·∇c ile orantılı.
    k = k_0 · f([Mg]) olduğu için Mg arttıkça etkin kuvvet değişir.
    Bu panel, etkin kemotaktik kuvveti Mg'ye karşı gösterir.
    """
    mg_smooth = np.linspace(0, 16, 400)
    f = mg_modulation(mg_smooth, **MG_PARAMS)
    k_eff = K_0 * f                      # etkin TAF duyarlılığı
    # TAF gradyanı sabit (∇c = 1, çünkü c = x), etkin kuvvet ∝ k_eff · ∇c
    grad_c = 1.0
    chemotactic_force = k_eff * grad_c

    ax.plot(mg_smooth, chemotactic_force, color="darkblue", linewidth=2.5)

    # Fizyolojik ve optimum işaretleri
    ax.axvline(0.8, color="gray", linestyle="--", alpha=0.6)
    ax.axvline(8.0, color="green", linestyle=":", alpha=0.7)
    ax.annotate("Physiological\n(0.8 mM)", xy=(0.8, K_0 * mg_modulation(0.8, **MG_PARAMS)),
                xytext=(1.5, 130), fontsize=8, color="gray")
    ax.annotate("Optimum\n(~8 mM)", xy=(8.0, K_0 * mg_modulation(8.0, **MG_PARAMS)),
                xytext=(9.0, 200), fontsize=8, color="green")

    # Baz seviye çizgisi
    ax.axhline(K_0, color="red", linestyle="-.", alpha=0.5,
               label=f"Baseline k₀ = {K_0}")

    ax.set_xlabel("Magnesium [Mg²⁺] (mM)", fontsize=11)
    ax.set_ylabel("Effective chemotactic sensitivity  k·∇c", fontsize=11)
    ax.set_title("(A1) Effective Chemotactic Force vs Magnesium",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)


# ==============================================================================
# A2) TAF alanında tip hücre uzaysal dağılımı (2D CSV'lerden)
# ==============================================================================
def find_2d_tipcell_csv(mg):
    """Belirli bir Mg için son zaman noktasındaki 2D tip hücre ağı CSV'sini bul."""
    # Ana kod şu formatta kaydediyor:
    #   ..._Mg{mg}mM_..._Average2DTipCellNetwork_t{t}.csv
    pattern = os.path.join(OUTPUT_DIR, f"*Mg{mg}mM*Average2DTipCellNetwork_t20.csv")
    matches = glob.glob(pattern)
    if not matches:
        # t20 yoksa en yüksek t'yi dene
        pattern = os.path.join(OUTPUT_DIR, f"*Mg{mg}mM*Average2DTipCellNetwork_t*.csv")
        matches = sorted(glob.glob(pattern))
    return matches[-1] if matches else None


def plot_A2_spatial_distribution(ax):
    """
    Farklı Mg konsantrasyonlarında, tip hücrelerin x-ekseni boyunca
    (TAF gradyanı yönünde) ortalama yoğunluğunu gösterir.
    2D CSV'leri x-kolonu üzerinden toplayıp 1D profil çıkarır.
    """
    # Karşılaştırılacak temsili konsantrasyonlar
    mg_subset = [0.8, 5.0, 8.0, 12.0]
    colors = cm.viridis(np.linspace(0.1, 0.9, len(mg_subset)))

    found_any = False
    for mg, col in zip(mg_subset, colors):
        csv_file = find_2d_tipcell_csv(mg)
        if csv_file is None:
            continue
        found_any = True
        # CSV formatı: X, Y, value (flatten edilmiş NxN)
        data = np.loadtxt(csv_file, delimiter=",")
        X = data[:, 0]
        val = data[:, 2]
        # x-değerine göre grupla (TAF gradyanı yönü), ortalama al
        x_unique = np.unique(X)
        profile = np.array([val[X == xu].mean() for xu in x_unique])
        f_val = mg_modulation(mg, **MG_PARAMS)
        ax.plot(x_unique, profile, color=col, linewidth=2,
                label=f"[Mg]={mg} mM (f={f_val:.2f})")

    if not found_any:
        # 2D CSV bulunamazsa bilgilendirici mesaj
        ax.text(0.5, 0.5,
                "2D tip hücre ağı CSV'leri bulunamadı.\n"
                "Ana kodu çalıştırdıktan sonra\n"
                "bu panel otomatik dolacak.\n\n"
                "(Aranan: *Mg{x}mM*Average2DTipCellNetwork_t*.csv)",
                ha="center", va="center", fontsize=10, color="darkred",
                transform=ax.transAxes,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    ax.set_xlabel("Position x  (parent vessel → tumour)", fontsize=11)
    ax.set_ylabel("Mean tip-cell density", fontsize=11)
    ax.set_title("(A2) Tip-Cell Spatial Distribution along TAF Gradient",
                 fontsize=12, fontweight="bold")
    if found_any:
        ax.legend(fontsize=9)
    ax.grid(alpha=0.3)


# ==============================================================================
# B) Mg → (k, P_p, P_m) parametre ilişkileri + biyolojik yollar
# ==============================================================================
def plot_B_parameters(axes):
    """Üç ABM parametresinin Mg ile nasıl ölçeklendiğini ayrı panellerde,
    her birinin şemadaki biyolojik yol etiketiyle gösterir."""
    mg_smooth = np.linspace(0, 16, 400)
    f = mg_modulation(mg_smooth, **MG_PARAMS)

    # (parametre verisi, baz, etiket, renk, biyolojik yol)
    params = [
        (K_0 * f, K_0, "k  (TAF sensitivity)", "tab:blue",
         "VEGFA–VEGFR2 axis", "k"),
        (P_P_0 * f, P_P_0, "P_p  (branching prob.)", "tab:orange",
         "Notch1 suppression ↓", "P_p"),
        (np.minimum(1.0, P_M_0 * f), P_M_0, "P_m  (movement prob.)", "tab:green",
         "YAP nuclear translocation", "P_m"),
    ]

    for ax, (vals, base, ylabel, col, pathway, sym) in zip(axes, params):
        ax.plot(mg_smooth, vals, color=col, linewidth=2.5)
        ax.axhline(base, color="red", linestyle="-.", alpha=0.5,
                   label=f"Baseline = {base:g}")
        ax.axvline(0.8, color="gray", linestyle="--", alpha=0.5)
        ax.axvspan(7.0, 8.0, color="gold", alpha=0.15)

        # P_m için doygunluk notu
        if sym == "P_m":
            ax.annotate("saturated at 1.0\n(P_m,0 = 1)", xy=(8, 1.0),
                        xytext=(9, 0.85), fontsize=8, color="darkgreen",
                        arrowprops=dict(arrowstyle="->", color="darkgreen", alpha=0.6))

        ax.set_xlabel("Magnesium [Mg²⁺] (mM)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(f"Mg²⁺ → {sym}\n[{pathway}]", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)


# ==============================================================================
# ANA ÜRETİM
# ==============================================================================
def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    # --------------------------------------------------------------
    # FİGÜR A: TAF gradyanı × Mg (2 panel)
    # --------------------------------------------------------------
    figA, axesA = plt.subplots(1, 2, figsize=(15, 5.5))
    plot_A1_chemotactic_force(axesA[0])
    plot_A2_spatial_distribution(axesA[1])
    figA.suptitle("TAF Gradient × Magnesium Relationship",
                  fontsize=14, fontweight="bold", y=1.02)
    figA.tight_layout()
    pathA = os.path.join(SAVE_DIR, "Fig_A_TAF_Mg_Relationship.png")
    figA.savefig(pathA, dpi=200, bbox_inches="tight")
    plt.close(figA)
    print(f"Kaydedildi: {pathA}")

    # --------------------------------------------------------------
    # FİGÜR B: Mg → (k, P_p, P_m) parametreleri (3 panel)
    # --------------------------------------------------------------
    figB, axesB = plt.subplots(1, 3, figsize=(18, 5.5))
    plot_B_parameters(axesB)
    figB.suptitle("Magnesium Modulation of Model Parameters "
                  "(with biological pathways)",
                  fontsize=14, fontweight="bold", y=1.02)
    figB.tight_layout()
    pathB = os.path.join(SAVE_DIR, "Fig_B_Mg_Parameter_Relationships.png")
    figB.savefig(pathB, dpi=200, bbox_inches="tight")
    plt.close(figB)
    print(f"Kaydedildi: {pathB}")

    # --------------------------------------------------------------
    # FİGÜR C: f([Mg]) modülasyon eğrisi + ağ metrikleri (özet)
    # --------------------------------------------------------------
    summary_csv = os.path.join(OUTPUT_DIR, "MgScan_M500_results.csv")
    if os.path.exists(summary_csv):
        df = pd.read_csv(summary_csv)
        M = int(df["M"].iloc[0])
        sqrtM = np.sqrt(M)

        figC, axesC = plt.subplots(1, 2, figsize=(15, 5.5))

        # Sol: modülasyon faktörü f([Mg])
        mg_smooth = np.linspace(0, 16, 400)
        f_smooth = mg_modulation(mg_smooth, **MG_PARAMS)
        axesC[0].plot(mg_smooth, f_smooth, color="purple", linewidth=2.5)
        axesC[0].scatter(df["Mg"], df["f"], color="red", s=60, zorder=5,
                         label="Sampled concentrations")
        axesC[0].axvspan(7.0, 8.0, color="gold", alpha=0.15)
        axesC[0].set_xlabel("Magnesium [Mg²⁺] (mM)", fontsize=11)
        axesC[0].set_ylabel("Modulation factor f([Mg])", fontsize=11)
        axesC[0].set_title("(C1) Biphasic Modulation Function",
                           fontsize=12, fontweight="bold")
        axesC[0].legend(fontsize=9)
        axesC[0].grid(alpha=0.3)

        # Sağ: üç ağ metriği normalize edilmiş (baza göre kat)
        for col, lbl, c, mk in [
            ("reached_tumor", "Tumour reaching", "tab:red", "o"),
            ("total_loops", "Anastomosis loops", "tab:blue", "s"),
            ("tip_cells_final", "Tip-cell count", "tab:green", "^"),
        ]:
            base = df.iloc[0][col]
            axesC[1].plot(df["Mg"], df[col] / base, marker=mk, color=c,
                          linewidth=2, markersize=6, label=lbl)
        axesC[1].axvspan(7.0, 8.0, color="gold", alpha=0.15)
        axesC[1].axhline(1.0, color="gray", linestyle="--", alpha=0.5)
        axesC[1].set_xlabel("Magnesium [Mg²⁺] (mM)", fontsize=11)
        axesC[1].set_ylabel("Fold-change vs baseline (0.8 mM)", fontsize=11)
        axesC[1].set_title("(C2) Network Metrics (normalised)",
                           fontsize=12, fontweight="bold")
        axesC[1].legend(fontsize=9)
        axesC[1].grid(alpha=0.3)

        figC.suptitle("Magnesium Effect: Modulation Function and Network Response",
                      fontsize=14, fontweight="bold", y=1.02)
        figC.tight_layout()
        pathC = os.path.join(SAVE_DIR, "Fig_C_Modulation_and_Metrics.png")
        figC.savefig(pathC, dpi=200, bbox_inches="tight")
        plt.close(figC)
        print(f"Kaydedildi: {pathC}")
    else:
        print(f"UYARI: {summary_csv} bulunamadı, Figür C atlandı.")

    print("\nTüm grafikler tamamlandı.")


if __name__ == "__main__":
    main()