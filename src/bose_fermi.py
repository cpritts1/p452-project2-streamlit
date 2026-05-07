"""Fast dimensionless Bose-Fermi TF/LDA density-profile solver.

Model assumptions:
- spherical harmonic traps
- bosons in the Thomas-Fermi approximation
- fermions in local-density approximation
- dimensionless units
- fermion pressure term EF[nF] = AF*nF^(2/3)
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def trap_potential(r, m=1.0, omega=1.0):
    return 0.5 * m * omega**2 * r**2


def _estimate_mu_boson(NB, gB, mB, omegaB):
    """Analytic TF estimate for noninteracting boson cloud chemical potential."""
    alpha = 0.5 * mB * omegaB**2
    # NB = (8*pi/(15*gB)) * mu * (mu/alpha)^(3/2)
    denom = (8.0 * np.pi / (15.0 * gB)) * alpha ** (-1.5)
    return max((NB / denom) ** (2.0 / 5.0), 1e-6)


def _estimate_mu_fermion(NF, AF, mF, omegaF, r_max=8.0, Nr=250):
    """Fast numerical estimate for noninteracting fermion chemical potential."""
    r = np.linspace(0.0, r_max, Nr)
    VF = trap_potential(r, mF, omegaF)
    weight = 4.0 * np.pi * r**2

    def number_for_mu(mu):
        n = np.maximum((mu - VF) / AF, 0.0) ** 1.5
        return np.trapezoid(weight * n, r)

    lo, hi = 1e-8, 1.0
    while number_for_mu(hi) < NF:
        hi *= 2.0
        if hi > 1e4:
            break

    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if number_for_mu(mid) < NF:
            lo = mid
        else:
            hi = mid
    return max(0.5 * (lo + hi), 1e-6)


def solve_density_profiles(
    gB=1.0,
    gBF=0.0,
    omegaB=1.0,
    omegaF=1.0,
    mB=1.0,
    mF=1.0,
    NB_target=1000,
    NF_target=1000,
    AF=1.0,
    r_max=8.0,
    Nr=250,
    max_iter=80,
    mix=0.12,
    tol=1e-6,
    max_nfev=45,
):
    """Solve coupled density profiles quickly enough for an interactive app.

    Returns a dictionary containing r, nB, nF, chemical potentials, integrated
    particle numbers, and optimizer status. Strong attractive couplings may fail
    or diverge, which is physically interpreted as approaching mean-field collapse.
    """
    if gB <= 0 or AF <= 0:
        raise ValueError("gB and AF must be positive for this simplified model.")

    r = np.linspace(0.0, r_max, int(Nr))
    VB = trap_potential(r, mB, omegaB)
    VF = trap_potential(r, mF, omegaF)
    weight = 4.0 * np.pi * r**2

    def integrate(n):
        return float(np.trapezoid(weight * n, r))

    def densities_from_mu(muB, muF):
        # Start from noninteracting profiles.
        nB = np.maximum((muB - VB) / gB, 0.0)
        nF = np.maximum((muF - VF) / AF, 0.0) ** 1.5

        last_err = np.inf
        for _ in range(int(max_iter)):
            nB_new = np.maximum((muB - VB - gBF * nF) / gB, 0.0)
            xF = np.maximum((muF - VF - gBF * nB_new) / AF, 0.0)

            # Clip prevents numerical overflow from unphysical runaway iterations.
            xF = np.clip(xF, 0.0, 1e6)
            nF_new = xF ** 1.5

            nB_next = (1.0 - mix) * nB + mix * nB_new
            nF_next = (1.0 - mix) * nF + mix * nF_new

            if not (np.all(np.isfinite(nB_next)) and np.all(np.isfinite(nF_next))):
                raise FloatingPointError("Density iteration diverged.")

            err = max(
                float(np.max(np.abs(nB_next - nB))),
                float(np.max(np.abs(nF_next - nF))),
            )
            nB, nF = nB_next, nF_next

            if err < tol or abs(last_err - err) < 1e-12:
                break
            last_err = err

        return nB, nF

    muB0 = _estimate_mu_boson(NB_target, gB, mB, omegaB)
    muF0 = _estimate_mu_fermion(NF_target, AF, mF, omegaF, r_max=r_max, Nr=max(120, min(300, int(Nr))))

    def residuals(log_mu):
        muB, muF = np.exp(log_mu)
        try:
            nB, nF = densities_from_mu(muB, muF)
            NB = integrate(nB)
            NF = integrate(nF)
            return np.array([
                (NB - NB_target) / max(NB_target, 1.0),
                (NF - NF_target) / max(NF_target, 1.0),
            ])
        except FloatingPointError:
            return np.array([1e3, 1e3])

    sol = least_squares(
        residuals,
        x0=np.log([muB0, muF0]),
        bounds=(np.log([1e-8, 1e-8]), np.log([1e4, 1e4])),
        xtol=1e-5,
        ftol=1e-5,
        gtol=1e-5,
        max_nfev=int(max_nfev),
    )

    muB, muF = np.exp(sol.x)
    nB, nF = densities_from_mu(muB, muF)
    NB = integrate(nB)
    NF = integrate(nF)

    return {
        "r": r,
        "nB": nB,
        "nF": nF,
        "muB": float(muB),
        "muF": float(muF),
        "NB": float(NB),
        "NF": float(NF),
        "success": bool(sol.success),
        "message": str(sol.message),
        "rel_err_B": float((NB - NB_target) / max(NB_target, 1.0)),
        "rel_err_F": float((NF - NF_target) / max(NF_target, 1.0)),
    }


def radius_where_nonzero(r, n, threshold=1e-4):
    if np.max(n) <= 0:
        return 0.0
    mask = n > threshold * np.max(n)
    return float(r[mask][-1]) if np.any(mask) else 0.0
