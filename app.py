import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from src.heisenberg import scan_sectors, spectrum_vs_field, magnetization_vs_field
from src.bose_fermi import solve_density_profiles, radius_where_nonzero

st.set_page_config(page_title="P452 Many-Body Simulator", layout="wide")
st.title("P452 Project 2: Many-Body Simulation Tool")
st.caption("Streamlit prototype: Heisenberg exact diagonalization + Bose-Fermi TF/LDA profiles.")

tab1, tab2, tab3 = st.tabs(["Heisenberg spectrum", "Magnetization", "Bose-Fermi mixture"])


@st.cache_data(show_spinner=True)
def cached_sector_scan(Lx, Ly, J, num_eigs, pbc, nup_min):
    return scan_sectors(Lx, Ly, J=J, num_eigs=num_eigs, pbc=pbc, nup_min=nup_min)


@st.cache_data(show_spinner=True)
def cached_bose_fermi(gB, gBF, omegaB, omegaF, mB, mF, NB, NF, AF, r_max, Nr, max_iter, mix):
    return solve_density_profiles(
        gB=gB,
        gBF=gBF,
        omegaB=omegaB,
        omegaF=omegaF,
        mB=mB,
        mF=mF,
        NB_target=NB,
        NF_target=NF,
        AF=AF,
        r_max=r_max,
        Nr=Nr,
        max_iter=max_iter,
        mix=mix,
    )


with tab1:
    st.header("Exact diagonalization: lowest energies vs field")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        L = st.selectbox("Square lattice size", [2, 4], index=1, key="spec_L")
    with c2:
        J = st.number_input("J", value=1.0, min_value=0.01, step=0.1, key="spec_J")
    with c3:
        num_eigs = st.slider("Eigenvalues per sector", 1, 6, 4, key="spec_eigs")
    with c4:
        pbc = st.checkbox("Periodic boundary conditions", value=True, key="spec_pbc")

    N = L * L
    st.info("For the spectrum, 2x2 and 4x4 are intended to run interactively. The 6x6 case is kept in the magnetization tab as a partial high-field demo.")

    if st.button("Run spectrum calculation", key="run_spec"):
        rows = cached_sector_scan(L, L, J, num_eigs, pbc, N // 2)
        h = np.linspace(0, 10, 201)
        levels = spectrum_vs_field(rows, h, num_levels=min(8, len(rows)))
        fig, ax = plt.subplots(figsize=(8, 5))
        for i in range(levels.shape[1]):
            ax.plot(h, levels[:, i], label=f"Level {i}")
        ax.set_xlabel("H/J")
        ax.set_ylabel("Energy")
        ax.set_title(f"{L}x{L} Heisenberg spectrum")
        ax.grid(True)
        ax.legend()
        st.pyplot(fig)
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


with tab2:
    st.header("Magnetization staircase")
    c1, c2, c3 = st.columns(3)
    with c1:
        mode = st.selectbox("Calculation", ["4x4 full sector scan", "6x6 partial high-field scan"])
    with c2:
        Jm = st.number_input("J", value=1.0, min_value=0.01, step=0.1, key="mag_J")
    with c3:
        eigs_mag = st.slider("Eigenvalues per sector", 1, 4, 1, key="mag_eigs")

    if mode.startswith("4x4"):
        L = 4
        nup_min = 8
    else:
        L = 6
        # 34...36 is intentionally very fast. 33 can be added but may be slow on laptops.
        nup_min = st.selectbox("6x6 sector range", [34, 33, 32], index=0, format_func=lambda x: f"n_up = {x} ... 36")
        st.warning("6x6 is a partial high-field calculation. Use n_up=34...36 for a quick demo; 32...36 can be much slower.")

    if st.button("Run magnetization calculation", key="run_mag"):
        N = L * L
        rows = cached_sector_scan(L, L, Jm, eigs_mag, True, nup_min)
        h = np.linspace(0, 10, 201)
        E0, mags = magnetization_vs_field(rows, h, N)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.step(h, mags, where="post")
        ax.set_xlabel("H/J")
        ax.set_ylabel(r"$S^z_{total}/N$")
        ax.set_title(f"{L}x{L} magnetization staircase")
        ax.grid(True)
        st.pyplot(fig)
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


with tab3:
    st.header("Bose-Fermi mixture density-profile calculator")
    st.write("Dimensionless spherical TF/LDA model. Defaults are intentionally lightweight for fast Streamlit interaction.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        gB = st.number_input("gB", value=1.0, min_value=0.01, step=0.1)
        NB = st.number_input("NB", value=1000, min_value=1, step=100)
    with c2:
        gBF_list_text = st.text_input("gBF values", value="-0.05, 0.0, 0.1, 0.3")
        NF = st.number_input("NF", value=1000, min_value=1, step=100)
    with c3:
        omegaB = st.number_input("omegaB", value=1.0, min_value=0.01, step=0.1)
        omegaF = st.number_input("omegaF", value=1.0, min_value=0.01, step=0.1)
    with c4:
        mB = st.number_input("mB", value=1.0, min_value=0.01, step=0.1)
        mF = st.number_input("mF", value=1.0, min_value=0.01, step=0.1)

    with st.expander("Advanced numerical settings"):
        c5, c6, c7, c8 = st.columns(4)
        with c5:
            Nr = st.slider("radial grid points Nr", 100, 600, 220, step=20)
        with c6:
            max_iter = st.slider("fixed-point max_iter", 30, 250, 80, step=10)
        with c7:
            mix = st.slider("mixing", 0.02, 0.30, 0.12, step=0.01)
        with c8:
            r_max = st.slider("r_max", 4.0, 12.0, 8.0, step=0.5)
        AF = st.number_input("AF, fermion pressure coefficient", value=1.0, min_value=0.01, step=0.1)

    if st.button("Generate density profiles"):
        try:
            gBF_values = [float(x.strip()) for x in gBF_list_text.split(",") if x.strip()]
        except ValueError:
            st.error("Could not parse gBF values. Use comma-separated numbers like -0.05, 0.0, 0.1")
            st.stop()

        figB, axB = plt.subplots(figsize=(8, 5))
        figF, axF = plt.subplots(figsize=(8, 5))
        summary = []

        for gBF in gBF_values:
            try:
                res = cached_bose_fermi(gB, gBF, omegaB, omegaF, mB, mF, int(NB), int(NF), AF, r_max, int(Nr), int(max_iter), float(mix))
                axB.plot(res["r"], res["nB"], label=f"gBF={gBF}")
                axF.plot(res["r"], res["nF"], label=f"gBF={gBF}")
                summary.append({
                    "gBF": gBF,
                    "muB": res["muB"],
                    "muF": res["muF"],
                    "NB solved": res["NB"],
                    "NF solved": res["NF"],
                    "rel err B": res["rel_err_B"],
                    "rel err F": res["rel_err_F"],
                    "nB(0)": float(res["nB"][0]),
                    "nF(0)": float(res["nF"][0]),
                    "RB approx": radius_where_nonzero(res["r"], res["nB"]),
                    "RF approx": radius_where_nonzero(res["r"], res["nF"]),
                    "converged": res["success"],
                })
            except Exception as e:
                st.warning(f"gBF={gBF} failed: {e}")

        axB.set_xlabel("r")
        axB.set_ylabel(r"$n_B(r)$")
        axB.set_title("Boson density profiles")
        axB.grid(True)
        axB.legend()
        st.pyplot(figB)

        axF.set_xlabel("r")
        axF.set_ylabel(r"$n_F(r)$")
        axF.set_title("Fermion density profiles")
        axF.grid(True)
        axF.legend()
        st.pyplot(figF)

        st.dataframe(pd.DataFrame(summary), use_container_width=True)
        st.caption("Large negative gBF may fail or show runaway behavior; that corresponds to the mean-field collapse tendency of an attractive mixture.")


st.markdown("""
### Notes for writeup
- The Heisenberg calculation uses fixed-$S^z$ sectors and sparse Lanczos diagonalization.
- The 6x6 option is intentionally partial because the central $S^z=0$ sector is too large for a laptop/web demo.
- The Bose-Fermi solver is dimensionless and assumes spherical symmetry, TF bosons, and LDA fermions.
- Large negative $g_{BF}$ can diverge, indicating mean-field collapse; large positive $g_{BF}$ leads toward phase separation.
""")
