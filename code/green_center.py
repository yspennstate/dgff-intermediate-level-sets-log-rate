"""Diagonal Green function at the centre of the square (Lemma 3.3 and Remark 3.4).

Computes G_N(c,c) - g log N at the centre node c = (N/2, N/2) exactly by the sine
basis of I - P on {1,...,N-1}^2, and compares it with
  b(centre) = c_0 + g log r_D(centre),  c_0 = (2 gamma_E + log 8)/pi,
  r_D(centre) = 4 sqrt(pi) / Gamma(1/4)^2   (conformal radius of the unit square).
Output: data/green_center.tsv
"""
import os
import sys
import numpy as np
from scipy.special import gamma as Gamma

G = 2 / np.pi
C0 = (2 * np.euler_gamma + np.log(8)) / np.pi
R_CENTRE = 4 * np.sqrt(np.pi) / Gamma(0.25) ** 2
B_CENTRE = C0 + G * np.log(R_CENTRE)


def centre_variance(n):
    k = np.arange(1, n)
    s2 = (2.0 / n) * np.sin(np.pi * k * (n // 2) / n) ** 2      # (2/N) sin^2(pi k c / N)
    half = np.sin(np.pi * k / (2 * n)) ** 2
    mu = half[:, None] + half[None, :]                          # eigenvalues of I - P
    return float(s2 @ (1.0 / mu) @ s2)


def main(out):
    rows = ['N\tG_N(c,c)-g*logN\tb_centre\tdifference\tN^2*difference']
    for n in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        d = centre_variance(n) - G * np.log(n)
        rows.append(f'{n}\t{d:.9f}\t{B_CENTRE:.9f}\t{d - B_CENTRE:.3e}\t{n * n * (d - B_CENTRE):.4f}')
    rows.append(f'# c0={C0:.9f} r_D(centre)={R_CENTRE:.9f}')
    with open(out, 'w') as f:
        f.write('\n'.join(rows) + '\n')
    print('\n'.join(rows))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join('data', 'green_center.tsv'))
