import numpy as np
from math import comb
from scipy.sparse import dok_matrix
from scipy.sparse.linalg import eigsh


def square_lattice_bonds(Lx: int, Ly: int, pbc: bool = True):
    bonds = set()

    def site(x, y):
        return x + Lx * y

    for x in range(Lx):
        for y in range(Ly):
            i = site(x, y)
            if pbc or x + 1 < Lx:
                bonds.add(tuple(sorted((i, site((x + 1) % Lx, y)))))
            if pbc or y + 1 < Ly:
                bonds.add(tuple(sorted((i, site(x, (y + 1) % Ly)))))
    return sorted(bonds)


def generate_basis_fixed_nup(N: int, n_up: int):
    return [state for state in range(2**N) if bin(state).count("1") == n_up]


def build_sparse_heisenberg_exchange(N: int, basis, bonds, J: float = 1.0):
    index = {state: i for i, state in enumerate(basis)}
    H = dok_matrix((len(basis), len(basis)), dtype=np.float64)

    for a, state in enumerate(basis):
        for i, j in bonds:
            si = 0.5 if ((state >> i) & 1) else -0.5
            sj = 0.5 if ((state >> j) & 1) else -0.5
            H[a, a] += J * si * sj
            if si != sj:
                flipped = state ^ (1 << i) ^ (1 << j)
                b = index.get(flipped)
                if b is not None:
                    H[b, a] += 0.5 * J
    return H.tocsr()


def lowest_sector_evals(Lx: int, Ly: int, n_up: int, J: float = 1.0, num_eigs: int = 4, pbc: bool = True):
    N = Lx * Ly
    basis = generate_basis_fixed_nup(N, n_up)
    bonds = square_lattice_bonds(Lx, Ly, pbc=pbc)
    H = build_sparse_heisenberg_exchange(N, basis, bonds, J=J)
    dim = len(basis)
    if dim == 1:
        evals = np.array([H[0, 0]])
    else:
        k = min(num_eigs, dim - 1)
        evals = eigsh(H, k=k, which="SA", return_eigenvectors=False)
        evals = np.sort(evals)
    return evals, dim


def scan_sectors(Lx: int, Ly: int, J: float = 1.0, num_eigs: int = 4, pbc: bool = True, nup_min=None):
    N = Lx * Ly
    if nup_min is None:
        nup_min = N // 2
    rows = []
    for n_up in range(nup_min, N + 1):
        evals, dim = lowest_sector_evals(Lx, Ly, n_up, J=J, num_eigs=num_eigs, pbc=pbc)
        Sz = n_up - N / 2
        for E in evals:
            rows.append({"n_up": n_up, "Sz_total": Sz, "E_exchange": float(E), "basis_dim": dim})
    return rows


def spectrum_vs_field(sector_rows, h_values, num_levels: int = 8):
    levels = []
    for h in h_values:
        energies = sorted(row["E_exchange"] - h * row["Sz_total"] for row in sector_rows)
        levels.append(energies[:num_levels])
    return np.array(levels)


def magnetization_vs_field(sector_rows, h_values, N: int):
    ground_E = []
    mags = []
    for h in h_values:
        candidates = [(row["E_exchange"] - h * row["Sz_total"], row["Sz_total"]) for row in sector_rows]
        E0, Sz0 = min(candidates, key=lambda x: x[0])
        ground_E.append(E0)
        mags.append(Sz0 / N)
    return np.array(ground_E), np.array(mags)
