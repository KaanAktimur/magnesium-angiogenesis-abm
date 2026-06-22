import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# --- 1. İki fazlı magnezyum modülasyon fonksiyonu ---
def mg_modulation(Mg, f_min, f_max, K, n, K_tox, m):
    """İki fazlı (biphasic) magnezyum modülasyon faktörü."""
    rising = Mg**n / (K**n + Mg**n)
    falling = K_tox**m / (K_tox**m + Mg**m)
    return f_min + (f_max - f_min) * rising * falling


# --- 2. Wang ve ark. (2025) scratch testi verisi ---
Mg_data = np.array([0.8, 5.0, 7.5, 10.0])
goc_yuzde = np.array([28.0, 47.0, 60.0, 43.0])
f_data = goc_yuzde / goc_yuzde[0]
print("Veri noktaları (çarpan olarak):", f_data)


# --- 3. curve_fit ile parametreleri bul (6 parametre serbest) ---
# p0 = başlangıç tahmini [f_min, f_max, K, n, K_tox, m]
p0 = [1.0, 2.5, 4.0, 4.0, 11.0, 6.0]
alt_sinir = [0.5, 1.0, 1.0, 1.0, 8.0, 1.0]
ust_sinir = [1.0, 5.0, 7.0, 12.0, 16.0, 12.0]

params, _ = curve_fit(
    mg_modulation, Mg_data, f_data,
    p0=p0, bounds=(alt_sinir, ust_sinir), maxfev=10000
)

f_min, f_max, K, n, K_tox, m = params

print("\nBulunan parametreler:")
print(f"  f_min  = {f_min:.3f}")
print(f"  f_max  = {f_max:.3f}")
print(f"  K      = {K:.3f}")
print(f"  n      = {n:.3f}")
print(f"  K_tox  = {K_tox:.3f}")
print(f"  m      = {m:.3f}")


# --- 4. Tepe noktasını bul ---
Mg_ince = np.linspace(0, 20, 500)
f_egri = mg_modulation(Mg_ince, f_min, f_max, K, n, K_tox, m)
tepe_idx = np.argmax(f_egri)
print(f"\nTepe konsantrasyonu: {Mg_ince[tepe_idx]:.2f} mM")
print(f"(Wang ve ark. ~7.5 mM bekliyor)")


# --- 5. Grafiği çiz ---
plt.figure(figsize=(8, 6))
plt.plot(Mg_ince, f_egri, 'b-', linewidth=2, label='İki fazlı eğri (curve_fit)')
plt.plot(Mg_data, f_data, 'ro', markersize=10, label='Wang ve ark. (2025) verisi')
plt.axhline(y=1.0, color='gray', linestyle='--', alpha=0.6, label='Fizyolojik (f = 1)')
plt.axvline(x=Mg_ince[tepe_idx], color='green', linestyle=':', alpha=0.7,
            label=f'Tepe ≈ {Mg_ince[tepe_idx]:.1f} mM')
plt.xlabel('Magnezyum konsantrasyonu [Mg²⁺] (mM)', fontsize=12)
plt.ylabel('Modülasyon faktörü f([Mg])', fontsize=12)
plt.title('Magnezyumun anjiyogenez üzerine iki fazlı doz-yanıt etkisi', fontsize=12)
plt.legend(fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('mg_biphasic_curve.png', dpi=150)
plt.show()
print("\nGrafik kaydedildi: mg_biphasic_curve.png")