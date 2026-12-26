# Light and the Cosmos: Verification & Analysis Code

Companion repository for **"Light and the Cosmos: Unifying Ballistic Bi-Photonic Dissipation with Cosmological Concordance"** (Matthew B. Minus, Prairie View A&M University, 2026).

This repository contains the Python scripts, systematic-error controls, and reproduction instructions for the Pantheon+SH0ES full-covariance fits (Table I), the linear flux-space robustness check, and the morphology-dependent evolving transverse-expansion ($\beta(z)$) analyses across HST/CANDELS and JWST/COSMOS2025.

## Repository Structure

```text
light-and-the-cosmos/
├── scripts/
│   ├── verify_biphoton_cosmology_cov.py   # Primary Table I fit (STAT+SYS, N=1,590)
│   ├── fit_flux_vs_z.py                   # Appendix direct flux-space check
│   ├── fit_evolving_beta_pantheon.py      # Pantheon+ beta=0 point-source baseline
│   ├── fit_evolving_beta_candels.py       # HST/CANDELS F160W beta(z) fit (N=5,094)
│   ├── fit_evolving_beta_jwst.py          # Supporting JWST/COSMOS2025 F444W check
│   ├── fetch_and_run_all_vdw.py           # Cross-match builder (VizieR / 3D-HST)
│   ├── check_per_field.py                 # GOODS-S / COSMOS / UDS replication
│   └── check_color_shift.py               # J-H (F125W-F160W) color control
├── data/
│   └── README.md                          # Upstream catalog links & filenames
├── figures/                               # Generated PNG/PDF figures
├── requirements.txt
└── LICENSE
