#!/usr/bin/env python3
"""
fit_evolving_beta_jwst.py
Fits an evolving transverse-expansion exponent beta(z) = beta_0 + beta_1 * z/(1+z)
to JWST/COSMOS2025 (cosmos2025_micro.parquet) using circularized F444W surface
brightness, fixed physical radius, and tight F150W - F277W color control.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import optimize
from astropy.cosmology import FlatLambdaCDM

cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)

PARQUET_PATH = "cosmos2025_micro.parquet"
BAND = "f444w"
Z_MIN, Z_MAX = 0.2, 2.5
M_MIN, M_MAX = -22.5, -21.0
R_ARC_MIN = 0.20
R_KPC_MIN, R_KPC_MAX = 1.5, 4.5
COL_MIN, COL_MAX = 0.35, 0.65

def load_sample():
    d = pd.read_parquet(PARQUET_PATH)
    z = d["zfinal"].to_numpy()
    re = d["rearc_f277w_sersic"].to_numpy()

    d["M_277"] = d["mag_model_f277w"].to_numpy() - cosmo.distmod(z).value
    d["r_kpc"] = re * (cosmo.kpc_proper_per_arcmin(z).value / 60.0)
    d["color_150_277"] = d["mag_model_f150w"].to_numpy() - d["mag_model_f277w"].to_numpy()

    # Raw observed circularized surface brightness (no Tolman subtraction yet)
    area_circ = np.pi * (re ** 2)
    d["mu_obs"] = d[f"mag_model_{BAND}"].to_numpy() + 2.5 * np.log10(area_circ)

    mask = (
        (d["zfinal"] >= Z_MIN) & (d["zfinal"] <= Z_MAX)
        & (d["M_277"] >= M_MIN) & (d["M_277"] <= M_MAX)
        & (d["rearc_f277w_sersic"] >= R_ARC_MIN)
        & (d["r_kpc"] >= R_KPC_MIN) & (d["r_kpc"] < R_KPC_MAX)
        & (d["color_150_277"] >= COL_MIN) & (d["color_150_277"] <= COL_MAX)
        & np.isfinite(d["mu_obs"])
    )
    sub = d.loc[mask].copy()
    print(f"[+] Loaded {PARQUET_PATH} ({BAND.upper()}): N = {len(sub)}")
    return sub

def mu_model(z, mu0, b0, b1=0.0):
    beta_z = b0 + b1 * (z / (1.0 + z))
    return mu0 + 2.5 * (2.0 + beta_z) * np.log10(1.0 + z)

def fit_models(z, y, label):
    n = len(z)

    # Model 1: Fixed Tolman (beta = 2.0), k = 1 (mu0)
    mu0_fix = np.mean(y - 10.0 * np.log10(1.0 + z))
    res1 = y - mu_model(z, mu0_fix, 2.0, 0.0)
    rss1 = np.sum(res1 ** 2)
    sig2 = rss1 / max(n - 1, 1)  # empirical variance baseline for relative AIC/BIC

    # Model 2: Free constant beta_0, k = 2 (mu0, b0)
    p2, cov2 = optimize.curve_fit(lambda zv, m0, b0: mu_model(zv, m0, b0, 0.0), z, y, p0=[mu0_fix, 2.0])
    se2 = np.sqrt(np.diag(cov2))
    rss2 = np.sum((y - mu_model(z, p2[0], p2[1], 0.0)) ** 2)

    # Model 3: Evolving beta(z) = beta_0 + beta_1 * z/(1+z), k = 3 (mu0, b0, b1)
    p3, cov3 = optimize.curve_fit(mu_model, z, y, p0=[p2[0], p2[1], 0.0])
    se3 = np.sqrt(np.diag(cov3))
    rss3 = np.sum((y - mu_model(z, p3[0], p3[1], p3[2])) ** 2)

    # Relative AIC and BIC using empirical scatter variance
    aic1, aic2, aic3 = rss1 / sig2 + 2 * 1, rss2 / sig2 + 2 * 2, rss3 / sig2 + 2 * 3
    bic1, bic2, bic3 = rss1 / sig2 + 1 * np.log(n), rss2 / sig2 + 2 * np.log(n), rss3 / sig2 + 3 * np.log(n)

    print(f"\n=== {label} (N = {n}) ===")
    print(f"  Fixed Tolman (beta=2) : mu0={mu0_fix:.3f} | dAIC= +0.0 | dBIC= +0.0")
    print(f"  Constant beta_0       : mu0={p2[0]:.3f}, b0={p2[1]:+.3f} +/- {se2[1]:.3f} | "
          f"dAIC={aic2-aic1:+.1f} | dBIC={bic2-bic1:+.1f}")
    print(f"  Evolving beta(z)      : mu0={p3[0]:.3f}, b0={p3[1]:+.3f} +/- {se3[1]:.3f}, "
          f"b1={p3[2]:+.3f} +/- {se3[2]:.3f} | dAIC={aic3-aic1:+.1f} | dBIC={bic3-bic1:+.1f}")

    return p2, se2, p3, se3, cov3

def main():
    sub = load_sample()
    disks = sub[sub["nsersic_f277w_sersic"] < 1.5]
    bulges = sub[sub["nsersic_f277w_sersic"] > 2.5]

    fit_all = fit_models(sub["zfinal"].to_numpy(), sub["mu_obs"].to_numpy(), "ALL")
    fit_d = fit_models(disks["zfinal"].to_numpy(), disks["mu_obs"].to_numpy(), "Disks (n < 1.5)")
    fit_b = fit_models(bulges["zfinal"].to_numpy(), bulges["mu_obs"].to_numpy(), "Bulges (n > 2.5)")

    # Plot 2-panel figure
    z_grid = np.linspace(Z_MIN, Z_MAX, 250)
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10.5})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 7.0), sharex=True)

    # Top panel: Observed surface brightness + Evolving beta(z) fits
    ax1.scatter(sub["zfinal"], sub["mu_obs"], s=4, color="gray", alpha=0.14,
                rasterized=True, label=rf"COSMOS2025 {BAND.upper()} ($N={len(sub):,}$)")
    p3_a = fit_all[2]
    ax1.plot(z_grid, mu_model(z_grid, p3_a[0], 2.0, 0.0), "k:", lw=1.6, label=r"Fixed Tolman ($\beta \equiv 2$)")
    ax1.plot(z_grid, mu_model(z_grid, *fit_d[2]), color="#1f77b4", lw=2.0,
             label=rf"Disks evolving $\beta(z)$ ($\beta_0={fit_d[2][1]:.2f}, \beta_1={fit_d[2][2]:+.2f}$)")
    ax1.plot(z_grid, mu_model(z_grid, *fit_b[2]), color="#d62728", lw=2.0, ls="--",
             label=rf"Bulges evolving $\beta(z)$ ($\beta_0={fit_b[2][1]:.2f}, \beta_1={fit_b[2][2]:+.2f}$)")
    ax1.invert_yaxis()
    ax1.set_ylabel(r"$\mu_{\mathrm{obs}}$ [mag arcsec$^{-2}$]")
    ax1.set_title(rf"JWST/COSMOS2025 ({BAND.upper()}): Fitting Evolving Transverse Expansion $\beta(z)$", fontsize=11.5)
    ax1.legend(fontsize=8.3, loc="lower left", frameon=True)
    ax1.grid(alpha=0.25, ls=":")

    # Bottom panel: Inferred beta(z) with 1-sigma confidence bands
    ax2.axhline(2.0, color="k", ls=":", lw=1.5, label=r"Standard Tolman ($\beta \equiv 2$)")
    ax2.axhline(0.0, color="gray", ls="--", lw=1.1, label=r"Pure Euclidean ($\beta \equiv 0$)")
    ax2.axvline(1.12, color="#2b5c9e", ls="--", lw=1.1, alpha=0.65, label=r"$z = 1.12$")

    f_z = z_grid / (1.0 + z_grid)
    for label, fit_res, color, ls in [
        ("Disks ($n < 1.5$)", fit_d, "#1f77b4", "-"),
        ("Bulges ($n > 2.5$)", fit_b, "#d62728", "--"),
    ]:
        _, _, p3, _, cov3 = fit_res
        b_hat = p3[1] + p3[2] * f_z
        b_var = cov3[1, 1] + (f_z ** 2) * cov3[2, 2] + 2.0 * f_z * cov3[1, 2]
        b_se = np.sqrt(np.maximum(b_var, 0.0))
        ax2.plot(z_grid, b_hat, color=color, ls=ls, lw=2.0, label=label)
        ax2.fill_between(z_grid, b_hat - b_se, b_hat + b_se, color=color, alpha=0.16)

    ax2.set_xlabel("Redshift $z$")
    ax2.set_ylabel(r"Transverse Exponent $\beta(z)$")
    ax2.legend(fontsize=8.3, loc="best", frameon=True)
    ax2.grid(alpha=0.25, ls=":")

    plt.tight_layout()
    out_name = f"fit_evolving_beta_jwst_{BAND}.png"
    plt.savefig(out_name, dpi=250, bbox_inches="tight")
    print(f"\nSaved plot -> {out_name}")

if __name__ == "__main__":
    main()