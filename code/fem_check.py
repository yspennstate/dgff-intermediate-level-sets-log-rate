"""Exact linear-algebra checks of the finite-element coupling (Section 2).

For the unit square with the SW-NE triangulation of mesh 1/N and the energy
(1/4) int |grad f|^2, this script
  (a) assembles the P1 stiffness matrix triangle by triangle and compares it
      with I - P, P the nearest-neighbour walk killed at the sides;
  (b) for m = kN builds the prolongation R (coarse nodal values -> fine nodal
      values of the same piecewise linear function) by barycentric evaluation and
      checks R^T A_m R = A_N;
  (c) checks, for the Galerkin projection h_N = P_N h_m written in nodal
      coordinates, Cov(h_N) = G_N, Cov(h_N, h_m) = G_N R^T, and that
      G_m - R G_N R^T (covariance of h_m - h_N) is positive semidefinite;
  (d) checks that the rows of R are nonnegative and sum to at most one.
Output: data/fem_check.tsv
"""
import os
import sys
import numpy as np


def nodes(n):
    idx = {}
    for i in range(1, n):
        for j in range(1, n):
            idx[(i, j)] = len(idx)
    return idx


def triangles(n):
    for i in range(n):
        for j in range(n):
            yield ((i, j), (i + 1, j), (i + 1, j + 1))      # below the diagonal
            yield ((i, j), (i + 1, j + 1), (i, j + 1))      # above the diagonal


def stiffness_assembled(n):
    idx = nodes(n)
    a = np.zeros((len(idx), len(idx)))
    h = 1.0 / n
    for tri in triangles(n):
        p = np.array(tri, float) * h
        # gradients of the barycentric coordinates
        mat = np.array([[1, p[0, 0], p[0, 1]], [1, p[1, 0], p[1, 1]], [1, p[2, 0], p[2, 1]]])
        area = abs(np.linalg.det(mat)) / 2
        grads = np.linalg.inv(mat)[1:, :].T          # row r = grad of lambda_r
        loc = 0.25 * area * grads @ grads.T
        for r in range(3):
            for s in range(3):
                if tri[r] in idx and tri[s] in idx:
                    a[idx[tri[r]], idx[tri[s]]] += loc[r, s]
    return a


def walk_precision(n):
    idx = nodes(n)
    a = np.eye(len(idx))
    for (i, j), k in idx.items():
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = (i + di, j + dj)
            if q in idx:
                a[k, idx[q]] -= 0.25
    return a


def coarse_value_weights(n, x, y):
    """Barycentric weights of the coarse P1 function at the point (x, y) in mesh units."""
    i, j = int(np.floor(x)), int(np.floor(y))
    i, j = min(i, n - 1), min(j, n - 1)
    p, q = x - i, y - j
    if p >= q:   # triangle (i,j),(i+1,j),(i+1,j+1)
        return [((i, j), 1 - p), ((i + 1, j), p - q), ((i + 1, j + 1), q)]
    return [((i, j), 1 - q), ((i + 1, j + 1), p), ((i, j + 1), q - p)]


def prolongation(n, k):
    m = n * k
    fi, ci = nodes(m), nodes(n)
    r = np.zeros((len(fi), len(ci)))
    for (i, j), row in fi.items():
        for node, w in coarse_value_weights(n, i / k, j / k):
            if node in ci and abs(w) > 0:
                r[row, ci[node]] += w
    return r


def main(out):
    lines = ['check\tN\tm\tvalue']
    for n in (3, 4, 6, 8, 12):
        err = np.max(np.abs(stiffness_assembled(n) - walk_precision(n)))
        lines.append(f'stiffness_minus_I_minus_P_maxabs\t{n}\t-\t{err:.3e}')
        assert err < 1e-12
    for n, k in ((3, 2), (4, 3), (3, 3), (5, 2), (4, 4), (6, 3)):
        m = n * k
        r = prolongation(n, k)
        an, am = walk_precision(n), walk_precision(m)
        gal = np.max(np.abs(r.T @ am @ r - an))
        gn, gm = np.linalg.inv(an), np.linalg.inv(am)
        proj = gn @ r.T @ am                     # nodal map h_m -> h_N (Galerkin projection)
        cov_nn = np.max(np.abs(proj @ gm @ proj.T - gn))
        cov_nm = np.max(np.abs(proj @ gm - gn @ r.T))
        resid_min = np.linalg.eigvalsh(gm - r @ gn @ r.T).min()
        wmin, wsum = r.min(), r.sum(axis=1).max()
        lines += [f'galerkin_RtAmR_minus_AN\t{n}\t{m}\t{gal:.3e}',
                  f'cov_hN_minus_GN\t{n}\t{m}\t{cov_nn:.3e}',
                  f'cov_hN_hm_minus_GN_Rt\t{n}\t{m}\t{cov_nm:.3e}',
                  f'min_eig_Gm_minus_RGNRt\t{n}\t{m}\t{resid_min:.3e}',
                  f'min_interp_weight\t{n}\t{m}\t{wmin:.3e}',
                  f'max_interp_rowsum\t{n}\t{m}\t{wsum:.6f}']
        assert gal < 1e-12 and cov_nn < 1e-10 and cov_nm < 1e-10
        assert resid_min > -1e-12 and wmin >= 0 and wsum <= 1 + 1e-12
    with open(out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join('data', 'fem_check.tsv'))
