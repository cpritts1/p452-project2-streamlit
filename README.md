# P452 Project 2 Streamlit App

Interactive prototype for:

1. Heisenberg model exact diagonalization on square lattices.
2. Magnetization staircase calculations using fixed-Sz sectors.
3. Dimensionless Bose-Fermi TF/LDA density profiles.

## Run locally

```bash
conda activate p452_quspin
pip install -r requirements.txt
streamlit run app.py
```

## Notes

- The default 6x6 calculation is intentionally partial and high-field only.
- The Bose-Fermi solver uses cached results and lightweight defaults for fast interaction.
- Strong attractive Bose-Fermi coupling can diverge, which is interpreted as the onset of mean-field collapse in this simplified model.
