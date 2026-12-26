#!/usr/bin/env python3
"""
Full-covariance Pantheon+SH0ES likelihood fitter for Manuscript 6
("Light and the Cosmos").

Requires in the same directory:
  - Pantheon+SH0ES.dat
  - Pantheon+SH0ES_STAT+SYS.cov
"""

import numpy as np
import pandas as pd
from scipy import integrate, linalg, optimize

C_KM_S = 299792.458
H0_FID = 73.04  # km/s/Mpc

# ------------------------------------------------------------------
# 1. Load data + full STAT+SYS covariance matrix
# ------------------------------------------------------------------
df = pd.read_csv(r"C:\Users\mminu\Downloads\Pantheon+SH0ES.dat", sep=r"\s+")
n_total = len(df)
print(f"[+] Loaded Pantheon+SH0ES.dat: N = {n_total}")

with open(r"C:\Users\mminu\Downloads\Pantheon+SH0ES_STAT+SYS.cov", "r") as f:
    n_cov = int(f.readline().strip())
cov_flat = np.loadtxt(r"C:\Users\mminu\Downloads\Pantheon+SH0ES_STAT+SYS.cov", skiprows=1)
assert n_cov == n_total and cov_flat.size == n_cov * n_cov, "Covariance size mismatch!"
C_full = cov_flat.reshape((n_cov, n_cov))

# Filter to Hubble flow (standard cosmology-only cut: zHD > 0.01)
# Change mask to np.ones(n_total, dtype=bool) if you want all 1,701 rows.
mask = (df["zHD"] > 0.01).values
z_obs = df.loc[mask, "zHD"].values
mu_obs = df.loc[mask, "MU_SH0ES"].values
C = C_full[np.ix_(mask, mask)]
N = len(z_obs)
print(f"[+] Using Hubble-flow cut (zHD > 0.01): N = {N}")

# Precompute Cholesky factor and C^{-1} @ 1 for fast analytic M-marginalization
cho = linalg.cho_factor(C, lower=True)
ones = np.ones(N)
Cinv_1 = linalg.cho_solve(cho, ones)
denom_M = float(ones @ Cinv_1)

def chi2_marg(mu_model):
    """Analytically marginalized chi^2 = d^T C^-1 d - (1^T C^-1 d)^2 / (1^T C^-1 1)."""
    diff = mu_obs - mu_model
    Cinv_d = linalg.cho_solve(cho, diff)
    best_M = float((ones @ Cinv_d) / denom_M)
    r = diff - best_M
    chi2 = float(r @ linalg.cho_solve(cho, r))
    return chi2, best_M

# ------------------------------------------------------------------
# 2. Cosmological models
# ------------------------------------------------------------------
def mu_lcdm(z, Om0):
    dL = np.zeros_like(z, dtype=float)
    f = lambda zp: 1.0 / np.sqrt(Om0 * (1.0 + zp) ** 3 + (1.0 - Om0))
    for i, zi in enumerate(z):
        val, _ = integrate.quad(f, 0.0, zi, epsrel=1e-9)
        dL[i] = (C_KM_S * (1.0 + zi) / H0_FID) * val
    return 5.0 * np.log10(dL) + 25.0

def mu_biphoton_evolving(z, a0, a1):
    dL = np.zeros_like(z, dtype=float)
    f = lambda zp: 1.0 / ((1.0 + zp) ** (a0 + a1 * zp / (1.0 + zp)))
    for i, zi in enumerate(z):
        val, _ = integrate.quad(f, 0.0, zi, epsrel=1e-9)
        dL[i] = (C_KM_S * (1.0 + zi) / H0_FID) * val
    return 5.0 * np.log10(dL) + 25.0

def mu_biphoton_const(z, alpha):
    if np.isclose(alpha, 1.0):
        dL = (C_KM_S / H0_FID) * (1.0 + z) * np.log(1.0 + z)
    else:
        dL = (C_KM_S * (1.0 + z) / (H0_FID * (1.0 - alpha))) * ((1.0 + z) ** (1.0 - alpha) - 1.0)
    return 5.0 * np.log10(dL) + 25.0

# ------------------------------------------------------------------
# 3. Fits
# ------------------------------------------------------------------
res_lcdm = optimize.minimize_scalar(
    lambda Om0: chi2_marg(mu_lcdm(z_obs, Om0))[0], bounds=(0.05, 0.8), method="bounded"
)
chi2_lcdm, M_lcdm = chi2_marg(mu_lcdm(z_obs, res_lcdm.x))

res_evol = optimize.minimize(
    lambda p: chi2_marg(mu_biphoton_evolving(z_obs, p[0], p[1]))[0],
    x0=[0.4, 0.9], bounds=[(-0.5, 1.5), (-2.0, 3.0)]
)
chi2_evol, M_evol = chi2_marg(mu_biphoton_evolving(z_obs, *res_evol.x))

def a1_for_j1(a0):
    return 0.5 * (2.0 - a0 - 2.0 * (a0 - 1.0) ** 2)

res_j1 = optimize.minimize_scalar(
    lambda a0: chi2_marg(mu_biphoton_evolving(z_obs, a0, a1_for_j1(a0)))[0],
    bounds=(0.0, 1.2), method="bounded"
)
a0_j1 = res_j1.x
a1_j1 = a1_for_j1(a0_j1)
chi2_j1, M_j1 = chi2_marg(mu_biphoton_evolving(z_obs, a0_j1, a1_j1))

res_const = optimize.minimize_scalar(
    lambda a: chi2_marg(mu_biphoton_const(z_obs, a))[0], bounds=(-0.5, 1.5), method="bounded"
)
chi2_const, M_const = chi2_marg(mu_biphoton_const(z_obs, res_const.x))

chi2_crit, M_crit = chi2_marg(mu_biphoton_const(z_obs, 1.0))
chi2_zwicky, M_zwicky = chi2_marg(mu_biphoton_const(z_obs, 0.0))

# ------------------------------------------------------------------
# 4. Print Table I summary
# ------------------------------------------------------------------
aic_ref = chi2_lcdm + 2 * 2
rows = [
    ("Flat LCDM (Om0, M)",           f"Om0={res_lcdm.x:.4f}",                  M_lcdm,   chi2_lcdm,   N - 2, 2),
    ("Bi-Photon Evolving (a0,a1,M)", f"a0={res_evol.x[0]:.4f}, a1={res_evol.x[1]:.4f}", M_evol, chi2_evol, N - 3, 3),
    ("Bi-Photon j0=1 (a0, M)",       f"a0={a0_j1:.4f} (a1={a1_j1:.4f})",       M_j1,     chi2_j1,     N - 2, 2),
    ("Bi-Photon Const (alpha, M)",   f"alpha={res_const.x:.4f}",               M_const,  chi2_const,  N - 2, 2),
    ("Critical Phase (alpha=1, M)",  "alpha=1.0 (fixed)",                      M_crit,   chi2_crit,   N - 1, 1),
    ("Static Zwicky (alpha=0, M)",   "alpha=0.0 (fixed)",                      M_zwicky, chi2_zwicky, N - 1, 1),
]

print("\n" + "=" * 95)
print(f"{'Model':<30} | {'Best-Fit':<24} | {'M':>8} | {'chi2/dof':>14} | {'chi2_red':>8} | {'dAIC':>7}")
print("-" * 95)
for name, bf, Mv, c2, dof, k in rows:
    print(f"{name:<30} | {bf:<24} | {Mv:+8.4f} | {c2:7.1f}/{dof:<6} | {c2/dof:8.4f} | {(c2 + 2*k - aic_ref):+7.1f}")
print("=" * 95)