import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.cosmology import FlatLambdaCDM

cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)

# 1. Load matched H-band + redshift sample (same cuts as radius check)
h = pd.read_csv("vdw2012_skelton_all5_matched.csv")
h = h[(h["z"] >= 0.1) & (h["z"] <= 1.4) & (h["mag"] < 24.5) & (h["r"] >= 0.20)].copy()
h["DM"] = cosmo.distmod(h["z"].to_numpy()).value
h["M_approx"] = h["mag"] - h["DM"]
h = h[(h["M_approx"] >= -22.5) & (h["M_approx"] <= -21.0)].copy()
kpc_per_arcsec = cosmo.kpc_proper_per_arcmin(h["z"].to_numpy()).value / 60.0
h["r_kpc"] = h["r"] * kpc_per_arcsec

def pick(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

c_h_ra  = pick(h, ["RAJ2000", "RA", "_RAJ2000", "ra"])
c_h_dec = pick(h, ["DEJ2000", "DEC", "DE", "_DEJ2000", "dec"])

# 2. Load raw all-5 catalog and isolate J-band (F125W) using column 'F'
raw = pd.read_csv("vdw2012_candels_all5.csv", low_memory=False)
print("Unique filter codes in 'F':", raw["F"].dropna().unique())

j = raw[raw["F"].astype(str).str.upper().str.contains("J|125")].copy()
j = j.dropna(subset=["RAJ2000", "DEJ2000", "mag", "r"])
j = j[(j["mag"] > 15) & (j["mag"] < 26) & (j["r"] > 0)].copy()
print(f"Found {len(j)} valid J-band (F125W) rows.")

# 3. Cross-match J-band to the H-band sample within 0.3"
sc_h = SkyCoord(ra=h[c_h_ra].to_numpy() * u.deg, dec=h[c_h_dec].to_numpy() * u.deg)
sc_j = SkyCoord(ra=j["RAJ2000"].to_numpy() * u.deg, dec=j["DEJ2000"].to_numpy() * u.deg)
idx, d2d, _ = sc_h.match_to_catalog_sky(sc_j)
good = d2d.arcsec <= 0.3

m = h[good].copy().reset_index(drop=True)
jm = j.iloc[idx[good]].reset_index(drop=True)
m["mag_J"] = jm["mag"].to_numpy()
m["r_J"] = jm["r"].to_numpy()
m["J_minus_H"] = m["mag_J"] - m["mag"]

# Surface brightness in J-band for matched rest-frame check
m["mu_J_obs"] = m["mag_J"] + 2.5 * np.log10(2.0 * np.pi * (m["r_J"] ** 2))
m["mu_J_res"] = m["mu_J_obs"] - 10.0 * np.log10(1.0 + m["z"])

# Trim extreme unphysical color matches
m = m[(m["J_minus_H"] > -1.0) & (m["J_minus_H"] < 2.5)].copy()
print(f"Matched {len(m)} galaxies with clean J - H color.\n")

def slope_with_err(x, y):
    if len(x) < 10:
        return np.nan, np.nan
    c, cov = np.polyfit(x, y, 1, cov=True)
    return c[0], np.sqrt(cov[0, 0])

# 4. Print J - H color slopes by fixed physical radius
r_bins = [(1.5, 3.0), (3.0, 4.5), (4.5, 6.5)]
print("=== Test 1: J - H Color Slopes by Physical Radius (0.1 <= z <= 1.4) ===")
for r0, r1 in r_bins:
    sub = m[(m["r_kpc"] >= r0) & (m["r_kpc"] < r1)]
    d = sub[sub["n"] < 1.5]
    b = sub[sub["n"] > 2.5]
    sd, ed = slope_with_err(d["z"], d["J_minus_H"])
    sb, eb = slope_with_err(b["z"], b["J_minus_H"])
    sep = (sb - sd) / np.sqrt(ed**2 + eb**2) if (np.isfinite(ed) and np.isfinite(eb)) else np.nan
    print(f"Bin {r0:.1f}–{r1:.1f} kpc | Disk: {sd:+.3f}±{ed:.3f} (N={len(d):>3}) | "
          f"Bulge: {sb:+.3f}±{eb:.3f} (N={len(b):>3}) | Bulge-Disk = {sb-sd:+.3f} mag/z ({sep:+.2f}σ)")

# 5. Matched rest-frame wavelength check (~0.73 um)
j_rf = m[(m["z"] >= 0.62) & (m["z"] <= 0.82)]
h_rf = m[(m["z"] >= 1.10) & (m["z"] <= 1.30)]

print("\n=== Test 2: Matched Rest-Frame Wavelength (~0.73 um) ===")
for label, df_s, col in [("J-band (z=0.62–0.82)", j_rf, "mu_J_res"),
                         ("H-band (z=1.10–1.30)", h_rf, "mu_tolman_res")]:
    d = df_s[df_s["n"] < 1.5][col]
    b = df_s[df_s["n"] > 2.5][col]
    print(f"  {label}: Disk med={d.median():.3f} (N={len(d):>3}) | "
          f"Bulge med={b.median():.3f} (N={len(b):>3}) | D - B = {d.median()-b.median():+.3f} mag")

# 6. Two-panel diagnostic figure
z_edges = np.array([0.1, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
z_cen = 0.5 * (z_edges[:-1] + z_edges[1:])
colors = ["#1f77b4", "#2ca02c", "#d62728"]

def binned_med(df, col):
    ys, es = [], []
    for z0, z1 in zip(z_edges[:-1], z_edges[1:]):
        s = df[(df["z"] >= z0) & (df["z"] < z1 + (1e-9 if z1 == z_edges[-1] else 0.0))][col]
        if len(s) >= 5:
            ys.append(s.median())
            es.append(1.253 * s.std() / np.sqrt(len(s)))
        else:
            ys.append(np.nan)
            es.append(np.nan)
    return np.array(ys), np.array(es)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 6.8), sharex=True)

for (r0, r1), color in zip(r_bins, colors):
    sub = m[(m["r_kpc"] >= r0) & (m["r_kpc"] < r1)]
    d = sub[sub["n"] < 1.5]
    b = sub[sub["n"] > 2.5]
    dy, de = binned_med(d, "J_minus_H")
    by, be = binned_med(b, "J_minus_H")
    ax1.errorbar(z_cen, dy, yerr=de, fmt="o-", color=color, lw=1.7, capsize=3,
                 label=f"Disk {r0:.1f}–{r1:.1f} kpc (N={len(d)})")
    ax1.errorbar(z_cen, by, yerr=be, fmt="^--", color=color, lw=1.5, capsize=3, alpha=0.85,
                 label=f"Bulge {r0:.1f}–{r1:.1f} kpc (N={len(b)})")

ax1.set_ylabel(r"$J - H$ (F125W $-$ F160W, mag)", fontsize=10)
ax1.set_title(r"SI Color Control: $J - H$ Evolution at Fixed Physical Radius", fontsize=10.5)
ax1.legend(fontsize=8.0, ncol=2, frameon=True, loc="best")
ax1.grid(alpha=0.25)

for (r0, r1), color in zip(r_bins[:2], colors[:2]):
    sub = m[(m["r_kpc"] >= r0) & (m["r_kpc"] < r1)]
    dy, de = binned_med(sub[sub["n"] < 1.5], "J_minus_H")
    by, be = binned_med(sub[sub["n"] > 2.5], "J_minus_H")
    diff = by - dy
    derr = np.sqrt(de**2 + be**2)
    ax2.errorbar(z_cen, diff, yerr=derr, fmt="s-", color=color, lw=1.7, capsize=3,
                 label=f"Bulge $-$ Disk ({r0:.1f}–{r1:.1f} kpc)")

ax2.axhline(0.0, color="gray", ls="--", lw=1.1)
ax2.set_xlabel("Redshift $z$", fontsize=10)
ax2.set_ylabel(r"$(J-H)_{\mathrm{bulge}} - (J-H)_{\mathrm{disk}}$ (mag)", fontsize=9.5)
ax2.legend(fontsize=8.5, frameon=True, loc="best")
ax2.grid(alpha=0.25)

plt.tight_layout()
plt.savefig("candels_color_check.png", dpi=200, bbox_inches="tight")
print("\nSaved figure -> candels_color_check.png")
