import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM

cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)

m = pd.read_csv("vdw2012_skelton_all5_matched.csv")
m = m[(m["z"] >= 0.2) & (m["z"] <= 1.5) & (m["mag"] < 24.5) & (m["r"] >= 0.20)].copy()
m["DM"] = cosmo.distmod(m["z"].to_numpy()).value
m["M_approx"] = m["mag"] - m["DM"]
bright = m[(m["M_approx"] >= -22.5) & (m["M_approx"] <= -21.0) & (m["z"] <= 1.2)].copy()

def slope_with_err(x, y):
    c, cov = np.polyfit(x, y, 1, cov=True)
    return c[0], np.sqrt(cov[0, 0])

print("=== Per-Field Check (z <= 1.2, r >= 0.20\", -22.5 <= M <= -21.0) ===")
for fld in ["G", "C", "U"]:
    sub = bright[bright["Fld"] == fld]
    d = sub[sub["n"] < 1.5]
    b = sub[sub["n"] > 2.5]
    sd, ed = slope_with_err(d["z"], d["mu_tolman_res"])
    sb, eb = slope_with_err(b["z"], b["mu_tolman_res"])
    sep = (sb - sd) / np.sqrt(ed**2 + eb**2)
    print(f"Field {fld}: Disk = {sd:+.3f}±{ed:.3f} (N={len(d):>3}) | "
          f"Bulge = {sb:+.3f}±{eb:.3f} (N={len(b):>3}) | diff = {sep:+.2f}σ")
