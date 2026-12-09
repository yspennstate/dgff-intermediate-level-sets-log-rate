"""High-precision checks of the elementary identities used in the proofs.

 (1) Gaussian moments: sqrt(v/2pi) int (it)^{2j}/(2j)! e^{-v t^2/2} dt = (-1)^j/(2^j j! v^j).
 (2) psi(z) = e^{z^2 b/2}/z:  psi''/psi = z^2 b^2 - b + 2/z^2, and min_b of this at real z is 7/(4 z^2).
 (3) shifted psi_t(z) = e^{t z f + z^2 b/2}/z:  psi_t''/psi_t = (t f + z b - 1/z)^2 + b + 1/z^2.
 (4) psi''''/psi = L1^4 + 6 L1^2 L2 + 4 L1 L3 + 3 L2^2 + L4 with L = log psi (used in mean_check.py).
 (5) Smoothed inversion: (1/2pi) int e^{zs} e^{-hz} sinh(hz)/(hz) / z dt on Re z = gamma equals the
     lower ramp phi(s-h), and with e^{+hz} the upper ramp phi(s+h), phi = 1_{[0,inf)} * U[-h,h].
 (6) Constants: gamma sqrt(2 pi g) = lambda sqrt(8 pi) and gamma^2 c0/2 = 2 c0 lambda^2/g
     (comparison with Biskup's Lemma 3.10); conformal radius of the unit square at its centre
     from the Schwarz-Christoffel map equals 4 sqrt(pi)/Gamma(1/4)^2.
 (7) Boundary-shift normalisation A_N of equation (3) of main.tex (proofs of Theorem 1.2(b) and
     Proposition 1.7(b), Remark 6.1): -d/d(delta) log A_N at delta=0+ equals
     2 + 2 lambda^2 - g/(2v), which tends to 2 + 2 lambda^2.
Output: data/identities.tsv
"""
import os
import sys
import mpmath as mp

mp.mp.dps = 30
rows = ['check\tvalue\ttarget']


def rec(name, value, target, tol):
    rows.append(f'{name}\t{mp.nstr(value, 15)}\t{mp.nstr(target, 15)}')
    assert abs(value - target) <= tol * (1 + abs(target)), name


v = mp.mpf('3.7')
for j in range(1, 5):
    val = mp.sqrt(v / (2 * mp.pi)) * mp.quad(lambda t: (1j * t) ** (2 * j) / mp.factorial(2 * j)
                                             * mp.exp(-v * t * t / 2), [-mp.inf, 0, mp.inf])
    rec(f'gauss_moment_j{j}', mp.re(val), (-1) ** j / (2 ** j * mp.factorial(j) * v ** j), 1e-20)

for z, b in ((mp.mpf('0.9'), mp.mpf('-1.3')), (mp.mpc('1.2', '0.3'), mp.mpf('0.7'))):
    psi = lambda w: mp.exp(w * w * b / 2) / w
    rec(f'psi2_ratio_z{z}', abs(mp.diff(psi, z, 2) / psi(z) - (z * z * b * b - b + 2 / z ** 2)), 0, 1e-15)
    l1, l2, l3, l4 = z * b - 1 / z, b + 1 / z ** 2, -2 / z ** 3, 6 / z ** 4
    r4 = l1 ** 4 + 6 * l1 ** 2 * l2 + 4 * l1 * l3 + 3 * l2 ** 2 + l4
    rec(f'psi4_ratio_z{z}', abs(mp.diff(psi, z, 4) / psi(z) - r4), 0, 1e-10)
for gam in (mp.mpf('0.5'), mp.mpf('1.4')):
    bmin = 1 / (2 * gam ** 2)
    rec(f'min_psi2_ratio_gamma{gam}', gam ** 2 * bmin ** 2 - bmin + 2 / gam ** 2, 7 / (4 * gam ** 2), 1e-25)

z, b, f, t = mp.mpf('1.1'), mp.mpf('-0.4'), mp.mpf('0.8'), mp.mpf('2.5')
psit = lambda w: mp.exp(t * w * f + w * w * b / 2) / w
rec('shifted_psi2_ratio', abs(mp.diff(psit, z, 2) / psit(z) - ((t * f + z * b - 1 / z) ** 2 + b + 1 / z ** 2)), 0, 1e-15)

h, gam = mp.mpf('0.3'), mp.mpf('1.0')
ramp = lambda s: min(max((s + h) / (2 * h), 0), 1)
for sign, shift in ((-1, -h), (1, h)):
    for s in (mp.mpf('-0.5'), mp.mpf('-0.1'), mp.mpf('0.05'), mp.mpf('0.25'), mp.mpf('0.7')):
        def integrand(tt):
            zz = gam + 1j * tt
            return mp.re(mp.exp(zz * s) * mp.exp(sign * h * zz) * mp.sinh(h * zz) / (h * zz) / zz)
        val = mp.quad(integrand, mp.linspace(-400, 400, 801)) / (2 * mp.pi)
        rec(f'inversion_{"lower" if sign < 0 else "upper"}_s{s}', val, ramp(s + shift), 2e-3)

g = 2 / mp.pi
c0 = (2 * mp.euler + mp.log(8)) / mp.pi
for lam in (mp.mpf('0.3'), mp.mpf('0.6')):
    gam = 2 * lam / mp.sqrt(g)
    rec(f'prefactor_lambda{lam}', gam * mp.sqrt(2 * mp.pi * g), lam * mp.sqrt(8 * mp.pi), 1e-25)
    rec(f'exponent_lambda{lam}', gam ** 2 * c0 / 2, 2 * c0 * lam ** 2 / g, 1e-25)
sc = mp.sqrt(2) / mp.quad(lambda s: 1 / mp.sqrt(1 - s ** 4), [0, 1]) / 2
rec('conformal_radius_centre', sc, 4 * mp.sqrt(mp.pi) / mp.gamma(mp.mpf(1) / 4) ** 2, 1e-10)

for lam in (mp.mpf('0.3'), mp.mpf('0.6')):
    beta2 = 4 * lam ** 2
    vv = g * mp.log(10 ** 8)
    def logA(dl):
        rho = 1 - dl
        w = vv + g * mp.log(rho)
        return 2 * mp.log(rho) + mp.log(vv / w) / 2 + (beta2 / 2) * (vv / w) * mp.log(rho)
    rec(f'boundary_exponent_lambda{lam}', -mp.diff(logA, mp.mpf('1e-12')), 2 + 2 * lam ** 2 - g / (2 * vv), 1e-8)

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join('data', 'identities.tsv')
with open(out, 'w') as fh:
    fh.write('\n'.join(rows) + '\n')
print('\n'.join(rows))
