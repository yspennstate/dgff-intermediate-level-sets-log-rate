# Programs for the numerical remarks of main.tex

All scripts are self-contained (Python 3 with NumPy, SciPy, mpmath).
Run from the folder containing main.tex; each writes one file in data/.

| Script | Remark in main.tex | Output | Run time |
|---|---|---|---|
| fem_check.py | Remark 2.4 (finite-element identities) | data/fem_check.tsv | ~1 s |
| green_center.py | Remark 3.4 (G_N at the centre vs b(centre)) | data/green_center.tsv | ~5 s |
| identities.py | Remarks 3.4 (conformal radius), 4.3, 5.3, 6.1 (Gaussian moments, derivative formulas, e^{-hz} pairing, constants, boundary exponent) | data/identities.tsv | ~1 min |
| mean_check.py | Remark 6.2 (exact means at finite N) | data/mean_check.tsv | ~3 s |

    OMP_NUM_THREADS=2 python3 -I code/fem_check.py data/fem_check.tsv
    OMP_NUM_THREADS=2 python3 -I code/green_center.py data/green_center.tsv
    python3 -I code/identities.py data/identities.tsv
    OMP_NUM_THREADS=2 python3 -I code/mean_check.py data/mean_check.tsv

The scripts assert the identities they check and stop with an error if one fails.
