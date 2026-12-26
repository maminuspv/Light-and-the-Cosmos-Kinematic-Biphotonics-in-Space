#!/usr/bin/env python3
"""
fit_evolving_beta_candels.py
Fits an evolving transverse-expansion exponent beta(z) = beta_0 + beta_1 * z/(1+z)
to HST/CANDELS (vdw2012_candels_table.csv + skelton2014_3dhst_table.csv) in F160W,
matching the JWST/COSMOS2025 F444W analysis for a direct cross-telescope check.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import optimize
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.cosmology import FlatLambdaCDM

cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)

VDW_PATH = "vdw2012_candels_table.csv"
SKEL_PATH = "skelton2014_3dhst_table.csv"

Z_MIN, Z_MAX = 0.2, 2.5
M_MIN, M_MAX = -22.5, -21.0
R_ARC_MIN = 0.20
R_KPC_MIN, R_KPC_MAX = 1.5, 4.5

def load_and_match_candels():
    df = pd.read_csv("vdw2012_skelton_all5_matched.csv")
    df = df[np.isfinite(df["z"]) & (df["z"] > 0.05) & np.isfinite(df["mag"]) & (df["mag"] < 24.5)].copy()

    z_v = df["z"].to_numpy()
    df["M_160"] = df["mag"].to_numpy() - cosmo.distmod(z_v).value
    df["r_kpc"] = df["r"].to_numpy() * (cosmo.kpc_proper_per_arcmin(z_v).value / 60.0)
    # Circularized effective area matching JWST F444W script
    df["mu_obs"] = df["mag"].to_numpy() + 2.5 * np.log10(np.pi * (df["r"].to_numpy() ** 2))

    sub = df[
        (df["z"] >= Z_MIN) & (df["z"] <= Z_MAX)
        & (df["M_160"] >= M_MIN) & (df["M_160"] <= M_MAX)
        & (df["r"] >= R_ARC_MIN)
        & (df["r_kpc"] >= R_KPC_MIN) & (df["r_kpc"] < R_KPC_MAX)
        & np.isfinite(df["mu_obs"])
    ].copy()

    print(f"[+] Loaded vdw2012_skelton_all5_matched.csv (F160W, {R_KPC_MIN}-{R_KPC_MAX} kpc): N = {len(sub)}")
    return sub

def mu_model(z, mu0, b0, b1=0.0):
    beta_z = b0 + b1 * (z / (1.0 + z))
    return mu0 + 2.5 * (2.0 + beta_z) * np.log10(1.0 + z)

def fit_models(z, y, label):
    n = len(z)
    mu0_fix = np.mean(y - 10.0 * np.log10(1.0 + z))
    rss1 = np.sum((y - mu_model(z, mu0_fix, 2.0, 0.0)) ** 2)
    sig2 = rss1 / max(n - 1, 1)

    p2, cov2 = optimize.curve_fit(lambda zv, m0, b0: mu_model(zv, m0, b0, 0.0), z, y, p0=[mu0_fix, 2.0])
    se2 = np.sqrt(np.diag(cov2))
    rss2 = np.sum((y - mu_model(z, p2[0], p2[1], 0.0)) ** 2)

    p3, cov3 = optimize.curve_fit(mu_model, z, y, p0=[p2[0], p2[1], 0.0])
    se3 = np.sqrt(np.diag(cov3))
    rss3 = np.sum((y - mu_model(z, p3[0], p3[1], p3[2])) ** 2)

    aic1, aic2, aic3 = rss1 / sig2 + 2, rss2 / sig2 + 4, rss3 / sig2 + 6
    bic1, bic2, bic3 = rss1 / sig2 + np.log(n), rss2 / sig2 + 2 * np.log(n), rss3 / sig2 + 3 * np.log(n)

    print(f"\n=== {label} (N = {n}) ===")
    print(f"  Fixed Tolman (beta=2) : mu0={mu0_fix:.3f} | dAIC= +0.0 | dBIC= +0.0")
    print(f"  Constant beta_0       : mu0={p2[0]:.3f}, b0={p2[1]:+.3f} +/- {se2[1]:.3f} | "
          f"dAIC={aic2-aic1:+.1f} | dBIC={bic2-bic1:+.1f}")
    print(f"  Evolving beta(z)      : mu0={p3[0]:.3f}, b0={p3[1]:+.3f} +/- {se3[1]:.3f}, "
          f"b1={p3[2]:+.3f} +/- {se3[2]:.3f} | dAIC={aic3-aic1:+.1f} | dBIC={bic3-bic1:+.1f}")
    return p2, se2, p3, se3, cov3

def main():
    sub = load_and_match_candels()
    disks = sub[sub["n"] < 1.5]
    bulges = sub[sub["n"] > 2.5]

    fit_all = fit_models(sub["z"].to_numpy(), sub["mu_obs"].to_numpy(), "ALL")
    fit_d = fit_models(disks["z"].to_numpy(), disks["mu_obs"].to_numpy(), "Disks (n < 1.5)")
    fit_b = fit_models(bulges["z"].to_numpy(), bulges["mu_obs"].to_numpy(), "Bulges (n > 2.5)")

    z_grid = np.linspace(Z_MIN, Z_MAX, 250)
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10.5})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 7.0), sharex=True)

    ax1.scatter(sub["z"], sub["mu_obs"], s=4, color="gray", alpha=0.14,
                rasterized=True, label=rf"CANDELS F160W ($N={len(sub):,}$)")
    p3_a = fit_all[2]
    ax1.plot(z_grid, mu_model(z_grid, p3_a[0], 2.0, 0.0), "k:", lw=1.6, label=r"Fixed Tolman ($\beta \equiv 2$)")
    ax1.plot(z_grid, mu_model(z_grid, *fit_d[2]), color="#1f77b4", lw=2.0,
             label=rf"Disks evolving $\beta(z)$ ($\beta_0={fit_d[2][1]:.2f}, \beta_1={fit_d[2][2]:+.2f}$)")
    ax1.plot(z_grid, mu_model(z_grid, *fit_b[2]), color="#d62728", lw=2.0, ls="--",
             label=rf"Bulges evolving $\beta(z)$ ($\beta_0={fit_b[2][1]:.2f}, \beta_1={fit_b[2][2]:+.2f}$)")
    ax1.invert_yaxis()
    ax1.set_ylabel(r"$\mu_{\mathrm{obs}}$ [mag arcsec$^{-2}$]")
    ax1.set_title(r"HST/CANDELS (F160W): Fitting Evolving Transverse Expansion $\beta(z)$", fontsize=11.5)
    ax1.legend(fontsize=8.3, loc="lower left", frameon=True)
    ax1.grid(alpha=0.25, ls=":")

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
    plt.savefig("fit_evolving_beta_candels_f160w.png", dpi=250, bbox_inches="tight")
    print("\nSaved plot -> fit_evolving_beta_candels_f160w.png")

if __name__ == "__main__":
    main()
