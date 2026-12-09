"""Exact means at finite N (Remark 6.2): E Y_N against E F_N - E F_N''/(2v).

For the DGFF on {1,...,N-1}^2 (covariance = Green function of simple random walk
killed at the sides), with g = 2/pi, v = g log N, a = 2 sqrt(g) lambda log N and
gamma = a/v, this computes exactly (up to floating point)
  E Y_N   = K_N^{-1} sum_x P(h_x >= a),          K_N = N^2 (log N)^{-1/2} exp(-a^2/(2v)),
  E F_N^{(k)}(gamma) = N^{-2} sum_x d^k/dz^k [ exp(z^2 d_x/2) / (sqrt(2 pi g) z) ] at z = gamma,
where d_x = G_N(x,x) - v.  It reports the second-order residual
  R_2 = E Y_N - E F_N + E F_N''/(2v)
and compares v^2 R_2 with E F_N''''/8, the next coefficient of the expansion.
Output: data/mean_check.tsv
"""
import os
import sys
import numpy as np
from scipy.special import log_ndtr

G = 2 / np.pi


def diag_green(n):
    k = np.arange(1, n)
    s2 = (2.0 / n) * np.sin(np.pi * np.outer(k, k) / n) ** 2
    half = np.sin(np.pi * k / (2 * n)) ** 2
    inv_mu = 1.0 / (half[:, None] + half[None, :])
    return s2 @ inv_mu @ s2.T          # entry (i,j) = G_N((i,j),(i,j))


def psi_derivatives(z, d):
    """psi(z) = exp(z^2 d/2)/z; returns psi, psi'', psi'''' (arrays over d)."""
    psi = np.exp(z * z * d / 2) / z
    l1 = z * d - 1 / z
    l2 = d + 1 / z ** 2
    l3 = -2 / z ** 3
    l4 = 6 / z ** 4
    r2 = l1 ** 2 + l2
    r4 = l1 ** 4 + 6 * l1 ** 2 * l2 + 4 * l1 * l3 + 3 * l2 ** 2 + l4
    return psi, psi * r2, psi * r4


def main(out):
    rows = ['N\tlambda\tv\tE_Y\tE_F\tminus_E_F2_over_2v\tR2\tv2_R2\tE_F4_over_8']
    for n in (64, 128, 256, 512, 1024, 2048):
        gdiag = diag_green(n)
        v = G * np.log(n)
        d = gdiag - v
        for lam in (0.3, 0.5, 0.65):
            a = 2 * np.sqrt(G) * lam * np.log(n)
            gam = a / v
            log_kn = 2 * np.log(n) - 0.5 * np.log(np.log(n)) - a * a / (2 * v)
            ey = np.sum(np.exp(log_ndtr(-a / np.sqrt(gdiag)) - log_kn))
            p0, p2, p4 = psi_derivatives(gam, d)
            c = 1 / (n * n * np.sqrt(2 * np.pi * G))
            ef, ef2, ef4 = c * p0.sum(), c * p2.sum(), c * p4.sum()
            r2 = ey - ef + ef2 / (2 * v)
            rows.append(f'{n}\t{lam}\t{v:.4f}\t{ey:.6f}\t{ef:.6f}\t{-ef2 / (2 * v):.6f}\t'
                        f'{r2:.3e}\t{v * v * r2:.4f}\t{ef4 / 8:.4f}')
    with open(out, 'w') as f:
        f.write('\n'.join(rows) + '\n')
    print('\n'.join(rows))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join('data', 'mean_check.tsv'))
