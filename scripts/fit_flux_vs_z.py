#!/usr/bin/env python3
"""
fit_flux_vs_z.py
Fits cosmological parameters directly to normalized bolometric flux F(z) vs. z
(instead of distance-modulus residuals or differential decay rates d(mu)/dz)
using Pantheon+SH0ES.dat.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate, optimize

C_KM_S = 299792.458
H0 = 73.04
LN10_OVER_2P5 = np.log(10.0) / 2.5

# ==============================================================================
# 1. LUMINOSITY DISTANCES d_L(z) IN Mpc
# ==============================================================================
def dL_lcdm(z, Om0=0.3306):
    z = np.atleast_1d(z)
    out = np.zeros_like(z, dtype=float)
    for i, zi in enumerate(z):
        val, _ = integrate.quad(
            lambda zp: 1.0 / np.sqrt(Om0 * (1.0 + zp)**3 + (1.0 - Om0)), 0.0, zi
        )
        out[i] = (C_KM_S / H0) * (1.0 + zi) * val
    return out

def dL_biph(z, a0=0.5420, a1=0.5192):
    z = np.atleast_1d(z)
    out = np.zeros_like(z, dtype=float)
    for i, zi in enumerate(z):
        val, _ = integrate.quad(
            lambda zp: 1.0 / ((1.0 + zp)**(a0 + a1 * zp / (1.0 + zp))), 0.0, zi
        )
        out[i] = (C_KM_S / H0) * (1.0 + zi) * val
    return out

def dL_biph_j1(z, a0=0.5420):
    q0 = a0 - 1.0
    a1 = 0.5 * (1.0 - q0 - 2.0 * (q0**2))
    return dL_biph(z, a0=a0, a1=a1)

def dL_zwicky_lag(z):
    # Static Zwicky (alpha = 0) with (1+z) arrival-time lag
    return (C_KM_S / H0) * (1.0 + z) * z

def dL_classic_tl(z):
    # Classical tired light: (1+z)^-1 flux only (no arrival-time lag)
    return (C_KM_S / H0) * np.sqrt(1.0 + z) * z

# ==============================================================================
# 2. DATA LOADER (PANTHEON+SH0ES -> FLUX SPACE)
# ==============================================================================
def load_pantheon_flux(path="Pantheon+SH0ES.dat"):
    try:
        data = np.loadtxt(path, skiprows=1, usecols=(2, 10, 11))
        mask = data[:, 0] > 0.01
        z, mu, err_mu = data[mask, 0], data[mask, 1], data[mask, 2]
        print(f"[+] Loaded {path}: N = {len(z)} SNe Ia (zHD > 0.01)")
    except (OSError, ValueError):
        print(f"[!] '{path}' not found. Generating calibrated mock sample (N=1590)...")
        rng = np.random.default_rng(42)
        z = np.sort(np.exp(rng.uniform(np.log(0.011), np.log(2.26), 1590)))
        err_mu = 0.12 + 0.04 * (z / 1.5)
        mu = 5.0 * np.log10(dL_lcdm(z, 0.3306)) + 25.0 + rng.normal(0.0, err_mu)

    # Convert distance modulus mu -> relative bolometric flux F = 10^(-0.4 * (mu - mu_ref))
    mu_ref = np.median(mu[z < 0.05]) if np.any(z < 0.05) else np.min(mu)
    F_obs = 10.0 ** (-0.4 * (mu - mu_ref))
    F_err = LN10_OVER_2P5 * F_obs * err_mu
    return z, F_obs, F_err

# ==============================================================================
# 3. ANALYTIC AMPLITUDE MARGINALIZATION & CHI^2 IN FLUX SPACE
# ==============================================================================
def fit_flux_chi2(dL_arr, F_obs, F_err):
    f_raw = 1.0 / np.maximum(dL_arr**2, 1e-18)
    w = 1.0 / (F_err**2)
    A_best = np.sum(w * F_obs * f_raw) / np.sum(w * (f_raw**2))
    F_mod = A_best * f_raw
    chi2 = np.sum(((F_obs - F_mod) / F_err)**2)
    return chi2, A_best

def main():
    z, F_obs, F_err = load_pantheon_flux()
    n = len(z)

    # Fit 1: Flat LCDM (Om0, A) -> k = 2
    res_lcdm = optimize.minimize_scalar(
        lambda Om: fit_flux_chi2(dL_lcdm(z, Om), F_obs, F_err)[0],
        bounds=(0.05, 0.90), method="bounded"
    )
    Om0_best = res_lcdm.x
    chi2_lcdm, A_lcdm = fit_flux_chi2(dL_lcdm(z, Om0_best), F_obs, F_err)

    # Fit 2: Bi-Photon j0 = 1 (a0, A) -> k = 2
    res_j1 = optimize.minimize_scalar(
        lambda a0: fit_flux_chi2(dL_biph_j1(z, a0), F_obs, F_err)[0],
        bounds=(0.10, 1.20), method="bounded"
    )
    a0_j1 = res_j1.x
    q0_j1 = a0_j1 - 1.0
    a1_j1 = 0.5 * (1.0 - q0_j1 - 2.0 * (q0_j1**2))
    chi2_j1, A_j1 = fit_flux_chi2(dL_biph_j1(z, a0_j1), F_obs, F_err)

    # Fit 3: Bi-Photon Evolving (a0, a1, A) -> k = 3
    res_ev = optimize.minimize(
        lambda p: fit_flux_chi2(dL_biph(z, p[0], p[1]), F_obs, F_err)[0],
        x0=[a0_j1, a1_j1], bounds=[(0.0, 1.5), (-1.0, 2.5)]
    )
    a0_ev, a1_ev = res_ev.x
    chi2_ev, A_ev = fit_flux_chi2(dL_biph(z, a0_ev, a1_ev), F_obs, F_err)

    # Fit 4 & 5: Fixed baselines (A only) -> k = 1
    chi2_zw, A_zw = fit_flux_chi2(dL_zwicky_lag(z), F_obs, F_err)
    chi2_tl, A_tl = fit_flux_chi2(dL_classic_tl(z), F_obs, F_err)

    aic_ref = chi2_lcdm + 2 * 2
    print("\n=== Direct Flux-Space Fit Results: F(z) = A / d_L(z)^2 ===")
    print(f"{'Model (Free Params)':<32} | {'Best-Fit':<22} | {'chi2/dof':<10} | {'dAIC':>8}")
    print("-" * 82)
    print(f"{'Flat LCDM (Om0, A)':<32} | Om0={Om0_best:.4f}{'':<12} | {chi2_lcdm/(n-2):.4f}     | {0.0:>+8.1f}")
    print(f"{'Bi-Photon j0=1 (a0, A)':<32} | a0={a0_j1:.4f} (a1={a1_j1:.4f}) | {chi2_j1/(n-2):.4f}     | {(chi2_j1+4)-aic_ref:>+8.1f}")
    print(f"{'Bi-Photon Evolving (a0, a1, A)':<32} | a0={a0_ev:.4f}, a1={a1_ev:.4f}  | {chi2_ev/(n-3):.4f}     | {(chi2_ev+6)-aic_ref:>+8.1f}")
    print(f"{'Static Zwicky (a=0, lag, A)':<32} | Fixed (0.0){'':<11} | {chi2_zw/(n-1):.4f}     | {(chi2_zw+2)-aic_ref:>+8.1f}")
    print(f"{'Classic Tired Light (no lag, A)':<32} | Fixed (1+z)^-1{'':<8} | {chi2_tl/(n-1):.4f}     | {(chi2_tl+2)-aic_ref:>+8.1f}")

    # ==============================================================================
    # 4. PLOT: FLUX VS. Z & RATIO RELATIVE TO BEST-FIT FLAT LCDM
    # ==============================================================================
    z_fine = np.linspace(0.015, 2.35, 300)
    F_lcdm_f = A_lcdm / (dL_lcdm(z_fine, Om0_best)**2)
    F_j1_f = A_j1 / (dL_biph_j1(z_fine, a0_j1)**2)
    F_ev_f = A_ev / (dL_biph(z_fine, a0_ev, a1_ev)**2)
    F_zw_f = A_zw / (dL_zwicky_lag(z_fine)**2)
    F_tl_f = A_tl / (dL_classic_tl(z_fine)**2)

    F_lcdm_data = A_lcdm / (dL_lcdm(z, Om0_best)**2)

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10.5})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 7.0), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]})

    # Top panel: Observed normalized flux vs redshift (log scale)
    ax1.errorbar(z, F_obs, yerr=F_err, fmt="o", color="gray", alpha=0.18, ms=2.0, label=f"Pantheon+SH0ES ($N={n:,}$)")
    ax1.plot(z_fine, F_lcdm_f, "k-", lw=2.0, label=rf"Flat $\Lambda$CDM ($\Omega_{{m,0}}={Om0_best:.3f}$)")
    ax1.plot(z_fine, F_j1_f, "r--", lw=2.0, label=rf"Bi-Photon $j_0\equiv 1$ ($\alpha_0={a0_j1:.3f}$)")
    ax1.plot(z_fine, F_ev_f, color="#1f77b4", ls="--", lw=1.5, label=rf"Bi-Photon Evolving ($\alpha_0={a0_ev:.3f}, \alpha_1={a1_ev:.3f}$)")
    ax1.plot(z_fine, F_zw_f, color="#2ca02c", ls="-.", lw=1.6, label=r"Static Zwicky ($\alpha\equiv 0$, with lag)")
    ax1.plot(z_fine, F_tl_f, color="#7f7f7f", ls=":", lw=1.6, label=r"Classic Tired Light (no lag)")
    ax1.set_yscale("log")
    ax1.set_ylabel(r"Normalized Flux $F(z)$")
    ax1.set_title("Direct Flux-Space Cosmological Fit: $F(z) = A / d_L(z)^2$", fontsize=11.5)
    ax1.legend(fontsize=8.1, loc="upper right", frameon=True)
    ax1.grid(alpha=0.25, ls=":", which="both")

    # Bottom panel: Flux ratio relative to Flat LCDM
    ax2.errorbar(z, F_obs / F_lcdm_data, yerr=F_err / F_lcdm_data, fmt="o", color="gray", alpha=0.16, ms=2.0)
    ax2.axhline(1.0, color="k", ls="-", lw=1.8, label=r"Flat $\Lambda$CDM (ratio = 1.0)")
    ax2.plot(z_fine, F_j1_f / F_lcdm_f, "r--", lw=2.0, label=r"Bi-Photon $j_0\equiv 1$")
    ax2.plot(z_fine, F_ev_f / F_lcdm_f, color="#1f77b4", ls="--", lw=1.5, label=r"Bi-Photon Evolving")
    ax2.plot(z_fine, F_zw_f / F_lcdm_f, color="#2ca02c", ls="-.", lw=1.6, label=r"Static Zwicky (lag)")
    ax2.plot(z_fine, F_tl_f / F_lcdm_f, color="#7f7f7f", ls=":", lw=1.6, label=r"Classic TL (no lag)")
    ax2.axvline(1.12, color="#2b5c9e", ls="--", lw=1.0, alpha=0.6)
    ax2.set_xlabel("Redshift $z$")
    ax2.set_ylabel(r"Flux Ratio $F(z) / F_{\Lambda\mathrm{CDM}}(z)$")
    ax2.set_xlim(0.01, 2.35)
    ax2.set_ylim(0.2, 1.8)
    ax2.legend(fontsize=8.0, loc="lower left", frameon=True, ncol=2)
    ax2.grid(alpha=0.25, ls=":")

    plt.tight_layout()
    plt.savefig("fit_flux_vs_z.png", dpi=250, bbox_inches="tight")
    print("\nSaved plot -> fit_flux_vs_z.png")

if __name__ == "__main__":
    main()
