from astroquery.vizier import Vizier
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u

CATALOG_ID = "J/ApJS/203/24"
MIRRORS = [
    "vizier.idia.ac.za",
    "vizier.china-vo.org",
    "vizier.cds.unistra.fr",
]

# 1. Pull the full van der Wel et al. (2012) catalog (all 5 CANDELS fields)
tables = None
used_mirror = None
for mirror in MIRRORS:
    print(f"Fetching full {CATALOG_ID} from {mirror} ...")
    try:
        v = Vizier(columns=["*"], row_limit=-1, timeout=300)
        v.VIZIER_SERVER = mirror
        catalog_list = v.get_catalogs(CATALOG_ID)
        if catalog_list and len(catalog_list) > 0:
            tables = catalog_list
            used_mirror = mirror
            break
    except Exception as exc:
        print(f"  Mirror {mirror} failed: {exc}")

if tables is None:
    raise RuntimeError(f"Could not fetch {CATALOG_ID} from any VizieR mirror.")

largest_idx = max(range(len(tables)), key=lambda i: len(tables[i]))
vdw = tables[largest_idx].to_pandas()
vdw.to_csv("vdw2012_candels_all5.csv", index=False)
print(f"Saved Table {largest_idx} ({len(vdw)} rows) from {used_mirror} -> vdw2012_candels_all5.csv")

if "Fld" in vdw.columns:
    print("Fields:", vdw["Fld"].value_counts().to_dict())
if "F" in vdw.columns:
    print("Filters:", vdw["F"].value_counts().to_dict())

# 2. Clean H-band (F160W) fits & cross-match against all 5 Skelton+14 fields
vdw = vdw[(vdw["F"] == "H") & (vdw["Q"] == 0)].copy()
vdw = vdw.dropna(subset=["RAJ2000", "DEJ2000", "mag", "r", "n"])
vdw = vdw[(vdw["r"] > 0) & (vdw["n"] > 0) & (vdw["mag"] > 15) & (vdw["mag"] < 26)]
print(f"Clean H-band rows across all fields: {len(vdw)}")

sk = pd.read_csv("skelton2014_3dhst_table.csv")
sk["z_best"] = np.where((sk["zsp"].notna()) & (sk["zsp"] > 0), sk["zsp"], sk["zpk"])
sk = sk.dropna(subset=["RAJ2000", "DEJ2000", "z_best"])
sk = sk[(sk["z_best"] >= 0.05) & (sk["z_best"] <= 3.5)].copy()

c_vdw = SkyCoord(ra=vdw["RAJ2000"].to_numpy() * u.deg, dec=vdw["DEJ2000"].to_numpy() * u.deg)
c_sk = SkyCoord(ra=sk["RAJ2000"].to_numpy() * u.deg, dec=sk["DEJ2000"].to_numpy() * u.deg)
idx, sep2d, _ = c_vdw.match_to_catalog_sky(c_sk)
good = sep2d < 0.5 * u.arcsec

m = vdw.iloc[good].reset_index(drop=True)
sk_m = sk.iloc[idx[good]].reset_index(drop=True)
m["z"] = sk_m["z_best"].to_numpy()
m["z_src"] = np.where((sk_m["zsp"].notna()) & (sk_m["zsp"] > 0), "spec", "phot")
m["mu_obs"] = m["mag"] + 2.5 * np.log10(2.0 * np.pi * (m["r"] ** 2))
m["mu_tolman_res"] = m["mu_obs"] - 10.0 * np.log10(1.0 + m["z"])
m.to_csv("vdw2012_skelton_all5_matched.csv", index=False)
print(f"Matched rows (<0.5\"): {len(m)} (spec: {(m['z_src']=='spec').sum()}, phot: {(m['z_src']=='phot').sum()})")

# 3. Resolved bright-slice check through z = 1.5
cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)
m = m[(m["z"] >= 0.2) & (m["z"] <= 1.5) & (m["mag"] < 24.5)].copy()
m["DM"] = cosmo.distmod(m["z"].to_numpy()).value
m["M_approx"] = m["mag"] - m["DM"]
bright = m[(m["M_approx"] >= -22.5) & (m["M_approx"] <= -21.0)].copy()

def slope_with_err(x, y):
    if len(x) < 10:
        return np.nan, np.nan
    c, cov = np.polyfit(x, y, 1, cov=True)
    return c[0], np.sqrt(cov[0, 0])

for r_min in [0.20, 0.22]:
    sub = bright[bright["r"] >= r_min].copy()
    d_all = sub[sub["n"] < 1.5]
    b_all = sub[sub["n"] > 2.5]

    print(f"\n=== ALL 5 FIELDS: -22.5 <= M <= -21.0, r >= {r_min:.2f}\", z <= 1.5 (N={len(sub)}) ===")
    bins = [0.2, 0.6, 0.8, 1.0, 1.2, 1.3, 1.5]
    print(f"{'z bin':<11} | {'D_N':>4} {'D_mu':>7} {'D_r\"':>5} | {'B_N':>4} {'B_mu':>7} {'B_r\"':>5} | {'D-B':>6}")
    print("-" * 68)
    for z0, z1 in zip(bins[:-1], bins[1:]):
        d = d_all[(d_all["z"] >= z0) & (d_all["z"] < z1)]
        b = b_all[(b_all["z"] >= z0) & (b_all["z"] < z1)]
        d_mu = d["mu_tolman_res"].median() if len(d) else np.nan
        b_mu = b["mu_tolman_res"].median() if len(b) else np.nan
        d_r = d["r"].median() if len(d) else np.nan
        b_r = b["r"].median() if len(b) else np.nan
        gap = d_mu - b_mu if (np.isfinite(d_mu) and np.isfinite(b_mu)) else np.nan
        print(f"[{z0:.1f},{z1:.1f}) | {len(d):>4} {d_mu:>7.3f} {d_r:>5.3f} | "
              f"{len(b):>4} {b_mu:>7.3f} {b_r:>5.3f} | {gap:>+6.3f}")

    print("Slope comparison (z <= 1.2 vs 1.3 <= z <= 1.5):")
    for label, s in [("Disk (n<1.5)", d_all), ("Bulge (n>2.5)", b_all)]:
        lo = s[s["z"] <= 1.2]
        hi = s[(s["z"] >= 1.3) & (s["z"] <= 1.5)]
        s_lo, e_lo = slope_with_err(lo["z"], lo["mu_tolman_res"])
        s_hi, e_hi = slope_with_err(hi["z"], hi["mu_tolman_res"])
        print(f"  {label:<13}: <=1.2: {s_lo:+.3f}±{e_lo:.3f} (N={len(lo)}) | "
              f"1.3-1.5: {s_hi:+.3f}±{e_hi:.3f} (N={len(hi)})")
